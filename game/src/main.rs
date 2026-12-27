use corruption::setup_game;

fn main() {
    unsafe {
        std::env::remove_var("WAYLAND_DISPLAY");
    }
    let mut app = setup_game();
    app.run();
}
