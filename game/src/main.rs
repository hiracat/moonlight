use corruption::setup_game;
use renderdoc::RenderDoc;

fn main() {
    if RenderDoc::<renderdoc::V140>::new().is_ok() {
        unsafe {
            std::env::remove_var("WAYLAND_DISPLAY");
        }
    } else {
        tracing::info!("renderdoc not attached, using wayland");
    }
    let mut app = setup_game();
    app.run();
}
