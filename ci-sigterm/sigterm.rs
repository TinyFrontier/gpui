use gpui::*;
use std::{process::Command, time::Duration};

struct Page;

impl Render for Page {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().bg(rgb(0x505050))
    }
}

fn terminate() {
    Command::new("sh").args(["-c", "kill -TERM $PPID"]).status().unwrap();
}

fn sleep(seconds: u64) {
    std::thread::sleep(Duration::from_secs(seconds));
}

fn main() {
    let mode = std::env::args().nth(1).unwrap();
    let headless = std::env::args().nth(2).is_some();
    let case = mode.clone();
    let app = if headless { gpui_platform::headless() } else { gpui_platform::application() };
    app.run(move |cx: &mut App| {
        println!("compositor {}", cx.compositor_name());
        let mode = case.clone();
        cx.on_app_quit(move |_| {
            println!("quit handler");
            if mode == "quitting" {
                terminate();
                sleep(1);
                terminate();
            }
            async { println!("quit handler done") }
        })
        .detach();
        if !headless {
            cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Page)).detach();
        }
        if case == "launch" {
            terminate();
        }
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_secs(1)).await;
            match case.as_str() {
                "once" | "slow" => terminate(),
                "twice" => { terminate(); terminate(); }
                "hang" => { terminate(); sleep(40); }
                "quitting" | "after" => cx.update(|cx| cx.quit()),
                "child" => {
                    Command::new("sh").args(["-c", "grep -E '^Sig(Blk|Ign|Cgt)' /proc/self/status"]).status().unwrap();
                    use std::os::unix::process::ExitStatusExt as _;
                    let status = Command::new("sh").args(["-c", "kill -TERM $$; sleep 1"]).status().unwrap();
                    println!("child ended by {:?}", status.signal());
                    cx.update(|cx| cx.quit());
                }
                _ => println!("ready"),
            }
        })
        .detach();
    });
    if mode == "slow" {
        println!("finishing");
        sleep(13);
    }
    if mode == "after" {
        println!("after run");
        terminate();
    }
    println!("finished");
}
