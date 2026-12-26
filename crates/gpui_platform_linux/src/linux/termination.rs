//! `SIGTERM`, with which the system asks an app to end, for example before a shutdown.

use std::{
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread::JoinHandle,
    time::Duration,
};

use gpui_util::ResultExt as _;
use parking_lot::Mutex;
use signal_hook::{
    consts::SIGTERM,
    flag,
    iterator::{Handle, Signals},
    low_level,
};

/// How long the event loop can take to stop after the thread got the signal.
const LIMIT: Duration = Duration::from_secs(if cfg!(test) { 3 } else { 10 });

/// Whether `SIGTERM` ends the process at once, as it does without a handler.
///
/// Removing a handler doesn't bring the default action back.
static ENDS_PROCESS: AtomicBool = AtomicBool::new(true);

/// How many [`Hold`]s there are, or `None` before the first one.
static HOLDS: Mutex<Option<usize>> = Mutex::new(None);

/// Keeps `SIGTERM` from ending the process until the last of these is dropped.
pub(super) struct Hold(());

impl Hold {
    pub(super) fn new() -> io::Result<Self> {
        let mut holds = HOLDS.lock();
        if holds.is_none() {
            flag::register_conditional_default(SIGTERM, &ENDS_PROCESS)?;
        }
        *holds = Some(holds.unwrap_or(0) + 1);
        ENDS_PROCESS.store(false, Ordering::SeqCst);
        Ok(Self(()))
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut holds = HOLDS.lock();
        *holds = holds.map(|count| count - 1);
        ENDS_PROCESS.store(*holds == Some(0), Ordering::SeqCst);
    }
}

/// Calls a function on `SIGTERM`, and ends the process if this isn't dropped in time after that.
pub(super) struct TerminationWatch {
    signals: Handle,
    stopped: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl TerminationWatch {
    /// The thread is its own because a frozen app can block every shared one.
    pub(super) fn start(quit: impl FnOnce() + Send + 'static) -> io::Result<Self> {
        let mut signals = Signals::new([SIGTERM])?;
        let handle = signals.handle();
        let (stopped, stop) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("SIGTERM".to_owned())
            .spawn(move || {
                if signals.forever().next().is_none() {
                    return;
                }
                quit();
                if stop.recv_timeout(LIMIT) == Err(RecvTimeoutError::Timeout) {
                    low_level::emulate_default_handler(SIGTERM).log_err();
                }
            })?;
        Ok(Self {
            signals: handle,
            stopped: Some(stopped),
            thread: Some(thread),
        })
    }
}

impl Drop for TerminationWatch {
    fn drop(&mut self) {
        self.stopped.take();
        self.signals.close();
        if let Some(thread) = self.thread.take() {
            thread.join().ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{os::unix::process::ExitStatusExt as _, rc::Rc, time::Duration};

    use futures::{FutureExt as _, select};
    use gpui::{App, Application, WindowingModes};
    use signal_hook::{consts::SIGTERM, low_level::raise};

    use crate::linux::LinuxPlatform;

    const CASE: &str = "GPUI_TEST_SIGTERM";
    const SAVED: &str = "the quit handler saved";
    const SURVIVED: &str = "the signal left the process running";

    #[test]
    fn sigterm_runs_the_quit_handlers() {
        if std::env::var_os(CASE).is_some() {
            run_app(terminate);
            std::process::exit(0);
        }
        let (output, signal) = run_child("sigterm_runs_the_quit_handlers");
        assert_eq!((output.matches(SAVED).count(), signal), (1, None));
    }

    #[test]
    fn sigterm_ends_an_app_that_hangs() {
        if std::env::var_os(CASE).is_some() {
            run_app(|_| {
                terminate_process();
                println!("{SURVIVED}");
                std::thread::sleep(Duration::from_secs(20));
            });
            std::process::exit(0);
        }
        let (output, signal) = run_child("sigterm_ends_an_app_that_hangs");
        assert!(output.contains(SURVIVED));
        assert_eq!((output.matches(SAVED).count(), signal), (0, Some(SIGTERM)));
    }

    #[test]
    fn sigterm_ends_the_process_after_the_last_run() {
        if std::env::var_os(CASE).is_some() {
            run_app(quit);
            run_app(terminate);
            terminate_process();
            std::process::exit(0);
        }
        let (output, signal) = run_child("sigterm_ends_the_process_after_the_last_run");
        assert_eq!((output.matches(SAVED).count(), signal), (2, Some(SIGTERM)));
    }

    #[test]
    fn sigterm_waits_for_the_last_of_two_runs() {
        if std::env::var_os(CASE).is_some() {
            run_app(|_| {
                std::thread::spawn(|| run_app(quit)).join().unwrap();
                terminate_process();
            });
            std::process::exit(0);
        }
        let (output, signal) = run_child("sigterm_waits_for_the_last_of_two_runs");
        assert_eq!((output.matches(SAVED).count(), signal), (2, None));
    }

    /// Quits once the event loop runs.
    fn quit(cx: &mut App) {
        cx.spawn(async |cx| cx.update(|cx| cx.quit())).detach();
    }

    fn terminate(_: &mut App) {
        terminate_process();
    }

    fn terminate_process() {
        raise(SIGTERM).unwrap();
    }

    /// Runs an app whose quit handler works for a while and gets another signal meanwhile.
    fn run_app(launch: impl FnOnce(&mut App) + 'static) {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        Application::with_platform(platform).run(|cx| {
            cx.on_app_quit(|cx| {
                terminate_process();
                let work = cx.background_executor().timer(Duration::from_millis(20));
                async {
                    work.await;
                    println!("{SAVED}");
                }
            })
            .detach();
            launch(cx);
        });
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "a wall-clock limit for a child process"
    )]
    fn run_child(name: &str) -> (String, Option<i32>) {
        let mut command = async_process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "--nocapture"])
            .arg(format!("linux::termination::tests::{name}"))
            .env(CASE, "")
            .kill_on_drop(true);
        let output = async_io::block_on(async {
            select! {
                output = command.output().fuse() => output.unwrap(),
                _ = async_io::Timer::after(Duration::from_secs(15)).fuse() => {
                    panic!("the child is still running")
                }
            }
        });
        let signal = output.status.signal();
        assert!(output.status.success() || signal.is_some(), "{output:?}");
        (String::from_utf8(output.stdout).unwrap(), signal)
    }
}
