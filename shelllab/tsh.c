/**
 * @file tsh.c
 * @brief Implements a small shell with job control and I/O redirection.
 *
 * The shell runs external programs in foreground or background process
 * groups and supports the quit, jobs, bg, and fg built-in commands.
 * Signal handlers track child status changes and forward terminal signals
 * to the foreground process group.
 *
 * @author Guo Yu <guoy@andrew.cmu.edu>
 */

#include "csapp.h"
#include "tsh_helper.h"

#include <assert.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/*
 * If DEBUG is defined, enable contracts and printing on dbg_printf.
 */
#ifdef DEBUG
/* When debugging is enabled, these form aliases to useful functions */
#define dbg_printf(...) printf(__VA_ARGS__)
#define dbg_requires(...) assert(__VA_ARGS__)
#define dbg_assert(...) assert(__VA_ARGS__)
#define dbg_ensures(...) assert(__VA_ARGS__)
#else
/* When debugging is disabled, no code gets generated for these */
#define dbg_printf(...)
#define dbg_requires(...)
#define dbg_assert(...)
#define dbg_ensures(...)
#endif

/* Function prototypes */
void eval(const char *cmdline);

void sigchld_handler(int sig);
void sigtstp_handler(int sig);
void sigint_handler(int sig);
void sigquit_handler(int sig);
void cleanup(void);

extern char **environ;

/**
 * @brief Initializes the shell and runs its command loop.
 *
 * Configures output, initializes the job list, and installs signal
 * handlers before reading commands from standard input.
 *
 * @param argc The number of command-line arguments.
 * @param argv The command-line arguments, including the program name.
 * @return 0 when standard input reaches EOF.
 *
 * "Each function should be prefaced with a comment describing the purpose
 *  of the function (in a sentence or two), the function's arguments and
 *  return value, any error cases that are relevant to the caller,
 *  any pertinent side effects, and any assumptions that the function makes."
 */
int main(int argc, char **argv) {
    int c;
    char cmdline[MAXLINE_TSH]; // Cmdline for fgets
    bool emit_prompt = true;   // Emit prompt (default)

    // Redirect stderr to stdout (so that driver will get all output
    // on the pipe connected to stdout)
    if (dup2(STDOUT_FILENO, STDERR_FILENO) < 0) {
        perror("dup2 error");
        exit(1);
    }

    // Parse the command line
    while ((c = getopt(argc, argv, "hvp")) != EOF) {
        switch (c) {
        case 'h': // Prints help message
            usage();
            break;
        case 'v': // Emits additional diagnostic info
            verbose = true;
            break;
        case 'p': // Disables prompt printing
            emit_prompt = false;
            break;
        default:
            usage();
        }
    }

    // Create environment variable
    if (putenv(strdup("MY_ENV=42")) < 0) {
        perror("putenv error");
        exit(1);
    }

    // Set buffering mode of stdout to line buffering.
    // This prevents lines from being printed in the wrong order.
    if (setvbuf(stdout, NULL, _IOLBF, 0) < 0) {
        perror("setvbuf error");
        exit(1);
    }

    // Initialize the job list
    init_job_list();

    // Register a function to clean up the job list on program termination.
    // The function may not run in the case of abnormal termination (e.g. when
    // using exit or terminating due to a signal handler), so in those cases,
    // we trust that the OS will clean up any remaining resources.
    if (atexit(cleanup) < 0) {
        perror("atexit error");
        exit(1);
    }

    // Install the signal handlers
    Signal(SIGINT, sigint_handler);   // Handles Ctrl-C
    Signal(SIGTSTP, sigtstp_handler); // Handles Ctrl-Z
    Signal(SIGCHLD, sigchld_handler); // Handles terminated or stopped child

    Signal(SIGTTIN, SIG_IGN);
    Signal(SIGTTOU, SIG_IGN);

    Signal(SIGQUIT, sigquit_handler);

    // Execute the shell's read/eval loop
    while (true) {
        if (emit_prompt) {
            printf("%s", prompt);

            // We must flush stdout since we are not printing a full line.
            fflush(stdout);
        }

        if ((fgets(cmdline, MAXLINE_TSH, stdin) == NULL) && ferror(stdin)) {
            perror("fgets error");
            exit(1);
        }

        if (feof(stdin)) {
            // End of file (Ctrl-D)
            printf("\n");
            return 0;
        }

        // Remove any trailing newline
        char *newline = strchr(cmdline, '\n');
        if (newline != NULL) {
            *newline = '\0';
        }

        // Evaluate the command line
        eval(cmdline);
    }

    return -1; // control never reaches here
}

/** @brief Blocks job control signals and saves the previous signal mask. */
static void block_job_signals(sigset_t *previous) {
    sigset_t mask;

    sigemptyset(&mask);
    sigaddset(&mask, SIGCHLD);
    sigaddset(&mask, SIGINT);
    sigaddset(&mask, SIGTSTP);
    sigprocmask(SIG_BLOCK, &mask, previous);
}

/** @brief Resumes a job specified by PID or by %JID. */
static void resume_job(const struct cmdline_tokens *token) {
    const char *command = token->argv[0];
    bool foreground = token->builtin == BUILTIN_FG;

    if (token->argc < 2) {
        printf("%s command requires PID or %%jobid argument\n", command);
        return;
    }

    const char *argument = token->argv[1];
    bool by_jid = argument[0] == '%';
    const char *number = by_jid ? argument + 1 : argument;
    char *end;

    errno = 0;
    long id = strtol(number, &end, 10);
    if (end == number || *end != '\0' || errno == ERANGE || id <= 0 ||
        id > INT_MAX) {
        printf("%s: argument must be a PID or %%jobid\n", command);
        return;
    }

    sigset_t previous;
    block_job_signals(&previous);

    jid_t jid = by_jid ? (jid_t)id : job_from_pid((pid_t)id);
    if (jid == 0 || !job_exists(jid)) {
        if (by_jid) {
            printf("%s: No such job\n", argument);
        } else {
            printf("(%ld): No such process\n", id);
        }
        sigprocmask(SIG_SETMASK, &previous, NULL);
        return;
    }

    pid_t pid = job_get_pid(jid);
    if (kill(-pid, SIGCONT) < 0) {
        if (errno != ESRCH) {
            perror("kill");
        }
        sigprocmask(SIG_SETMASK, &previous, NULL);
        return;
    }

    job_set_state(jid, foreground ? FG : BG);

    if (foreground) {
        while (fg_job() == jid) {
            sigsuspend(&previous);
        }
    } else {
        printf("[%d] (%ld) %s\n", jid, (long)pid, job_get_cmdline(jid));
    }

    sigprocmask(SIG_SETMASK, &previous, NULL);
}
/** @brief Connects a file to standard input or output in the child. */
static bool redirect_fd(const char *path, int target, int flags) {
    int fd = open(path, flags, 0666);
    if (fd < 0) {
        perror(path);
        return false;
    }

    if (fd == target) {
        return true;
    }

    bool ok = true;
    if (dup2(fd, target) < 0) {
        perror(path);
        ok = false;
    }

    if (close(fd) < 0) {
        perror(path);
        ok = false;
    }

    return ok;
}

/** @brief Writes the job list to standard output or a requested file. */
static void run_jobs(const char *outfile) {
    int fd = STDOUT_FILENO;
    if (outfile != NULL) {
        fd = open(outfile, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (fd < 0) {
            perror(outfile);
            return;
        }
    }

    sigset_t previous;
    block_job_signals(&previous);
    if (!list_jobs(fd)) {
        perror("jobs");
    }
    sigprocmask(SIG_SETMASK, &previous, NULL);

    if (outfile != NULL && close(fd) < 0) {
        perror(outfile);
    }
}

/**
 * @brief Parses and executes one command line.
 *
 * Built-in commands run in the shell. External commands run in a child
 * process with any requested I/O redirection. The shell waits for a
 * foreground job to exit or stop before reading the next command.
 *
 * @param cmdline The command line read by the shell.
 */
void eval(const char *cmdline) {
    struct cmdline_tokens token;
    parseline_return result = parseline(cmdline, &token);

    if (result == PARSELINE_ERROR || result == PARSELINE_EMPTY ||
        token.argc == 0) {
        return;
    }

    if (token.builtin == BUILTIN_QUIT) {
        exit(0);
    }

    if (token.builtin == BUILTIN_BG || token.builtin == BUILTIN_FG) {
        resume_job(&token);
        return;
    }

    if (token.builtin == BUILTIN_JOBS) {
        run_jobs(token.outfile);
        return;
    }

    if (token.builtin != BUILTIN_NONE) {
        return;
    }

    sigset_t previous;
    block_job_signals(&previous);

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        sigprocmask(SIG_SETMASK, &previous, NULL);
        return;
    }

    if (pid == 0) {
        setpgid(0, 0);
        Signal(SIGINT, SIG_DFL);
        Signal(SIGTSTP, SIG_DFL);
        Signal(SIGTTIN, SIG_DFL);
        Signal(SIGTTOU, SIG_DFL);
        sigprocmask(SIG_SETMASK, &previous, NULL);

        if (token.infile != NULL &&
            !redirect_fd(token.infile, STDIN_FILENO, O_RDONLY)) {
            _exit(1);
        }

        if (token.outfile != NULL &&
            !redirect_fd(token.outfile, STDOUT_FILENO,
                         O_WRONLY | O_CREAT | O_TRUNC)) {
            _exit(1);
        }

        execve(token.argv[0], token.argv, environ);
        perror(token.argv[0]);
        _exit(1);
    }

    setpgid(pid, pid);

    job_state state = result == PARSELINE_BG ? BG : FG;
    jid_t jid = add_job(pid, state, cmdline);

    if (jid == 0) {
        if (kill(pid, SIGKILL) < 0 && errno != ESRCH) {
            perror("kill");
        }
        sigprocmask(SIG_SETMASK, &previous, NULL);
        return;
    }

    if (state == BG) {
        printf("[%d] (%ld) %s\n", jid, (long)pid, cmdline);
    } else {
        while (fg_job() == jid) {
            sigsuspend(&previous);
        }
    }

    sigprocmask(SIG_SETMASK, &previous, NULL);
}
/*****************
 * Signal handlers
 *****************/
/**
 * @brief Reaps terminated children and records stopped jobs.
 * @param sig The signal number supplied by the kernel.
 */
void sigchld_handler(int sig) {
    int saved_errno = errno;
    sigset_t previous;
    block_job_signals(&previous);

    for (;;) {
        int status;
        pid_t pid = waitpid(-1, &status, WNOHANG | WUNTRACED);

        if (pid < 0 && errno == EINTR) {
            continue;
        }
        if (pid <= 0) {
            break;
        }

        jid_t jid = job_from_pid(pid);
        if (jid == 0) {
            continue;
        }

        if (WIFSTOPPED(status)) {
            job_set_state(jid, ST);
            sio_printf("Job [%d] (%ld) stopped by signal %d\n", jid, (long)pid,
                       WSTOPSIG(status));
        } else if (WIFSIGNALED(status)) {
            sio_printf("Job [%d] (%ld) terminated by signal %d\n", jid,
                       (long)pid, WTERMSIG(status));
            delete_job(jid);
        } else if (WIFEXITED(status)) {
            delete_job(jid);
        }
    }

    sigprocmask(SIG_SETMASK, &previous, NULL);
    errno = saved_errno;
}

/**
 * @brief Forwards SIGINT to the foreground process group, if one exists.
 * @param sig The signal number to forward.
 */
static void forward_to_fg(int sig) {
    int saved_errno = errno;
    sigset_t previous;
    block_job_signals(&previous);

    jid_t jid = fg_job();
    if (jid != 0) {
        pid_t pid = job_get_pid(jid);
        if (kill(-pid, sig) < 0 && errno != ESRCH) {
            sio_printf("Could not signal process group %ld\n", (long)pid);
        }
    }

    sigprocmask(SIG_SETMASK, &previous, NULL);
    errno = saved_errno;
}

/**
 * @brief Forwards SIGINT to the foreground process group, if one exists.
 * @param sig The signal number to forward.
 */
void sigint_handler(int sig) {
    forward_to_fg(sig);
}

/**
 * @brief Forwards SIGTSTP to the foreground process group, if one exists.
 * @param sig The signal number to forward.
 */
void sigtstp_handler(int sig) {
    forward_to_fg(sig);
}

/**
 * @brief Attempt to clean up global resources when the program exits.
 *
 * In particular, the job list must be freed at this time, since it may
 * contain leftover buffers from existing or even deleted jobs.
 */
void cleanup(void) {
    // Signals handlers need to be removed before destroying the joblist
    Signal(SIGINT, SIG_DFL);  // Handles Ctrl-C
    Signal(SIGTSTP, SIG_DFL); // Handles Ctrl-Z
    Signal(SIGCHLD, SIG_DFL); // Handles terminated or stopped child

    destroy_job_list();
}
