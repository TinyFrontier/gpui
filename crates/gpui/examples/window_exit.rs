use gpui::*;
use std::{sync::Arc, time::Duration};

struct Photos {
    shown: Option<Arc<RenderImage>>,
    frame: u32,
}

fn photo(value: u8) -> Arc<RenderImage> {
    let pixels = [value, 90, 200, 255].repeat(1200 * 1200);
    Arc::new(RenderImage::from_frames([ImageFrame::from_bgra(1200, 1200, pixels, Duration::ZERO).unwrap()]))
}

impl Render for Photos {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.frame += 1;
        if let Some(previous) = self.shown.take() {
            window.drop_image(previous).ok();
        }
        if self.frame > 6 {
            cx.quit();
        } else {
            window.request_animation_frame();
        }
        let next = photo(self.frame as u8 * 20);
        self.shown = Some(next.clone());
        div().size_full().child(img(ImageSource::Render(next)).size(px(300.)))
    }
}

fn threads() -> usize {
    std::fs::read_dir("/proc/self/task")
        .unwrap()
        .filter(|task| {
            std::fs::read_to_string(task.as_ref().unwrap().path().join("comm"))
                .is_ok_and(|name| name.starts_with("wgpu-atlas"))
        })
        .count()
}

fn main() {
    let wait: u64 = std::env::args().nth(1).unwrap().parse().unwrap();
    gpui_platform::application().run(|cx: &mut App| {
        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Photos { shown: None, frame: 0 })).detach();
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_secs(15)).await;
            eprintln!("timed out");
            cx.update(|cx| cx.quit());
        }).detach();
    });
    println!("after run: reclaim threads left {}", threads());
    std::thread::sleep(Duration::from_micros(wait));
    std::process::exit(0);
}
