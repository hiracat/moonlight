use corruption::setup_game;
use moonlight::core::RUNNING_UNDER_RENDERDOC;
use renderdoc::RenderDoc;

fn main() {
    if RenderDoc::<renderdoc::V140>::new().is_ok() {
        unsafe {
            std::env::remove_var("WAYLAND_DISPLAY");
        }
        RUNNING_UNDER_RENDERDOC.get_or_init(|| true);
    } else {
        tracing::info!("renderdoc not attached, using wayland");
        RUNNING_UNDER_RENDERDOC.get_or_init(|| false);
    }
    let mut app = setup_game();
    app.run();
}
