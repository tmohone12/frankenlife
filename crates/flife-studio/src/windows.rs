//! Main-thread Win32 presentation. Window coordinates and the drawable are
//! both client pixels. The renderer and controls never see a Windows handle.

use std::cell::RefCell;
use std::rc::Rc;

use flife_core::CoreError;
use fmn_frame::{FrameBuffer, FrameLayout, PixelFormat};
use fmn_render::ThreeDJob;
use fmn_render::metal::{
    ButtonSet, INPUT_QUEUE_CAPACITY, InputEvent, LogicalPoint, Modifiers, PointerButton,
    PresentOutcome, PresentationState, ScrollUnit, SurfaceMetrics,
};
use minifb::{InputCallback, Key, MouseButton, MouseMode, Window, WindowOptions};

use crate::controls::*;

mod gpu;
pub(crate) use gpu::Renderer;

pub(crate) fn render_view(
    renderer: &mut Option<Renderer>,
    view: &flife_manim::WorldView,
    job: &ThreeDJob<'_>,
) -> Result<FrameBuffer, CoreError> {
    match renderer {
        Some(gpu) => gpu.draw(view.camera(), &view.draws()?, job.bloom()),
        None => render(
            job,
            view.viewport().drawable(),
            view.preparation_threads().get(),
        ),
    }
}

fn failed(error: impl std::fmt::Display) -> CoreError {
    CoreError::StateConflict {
        operation: "draw Windows Studio frame",
        detail: error.to_string(),
    }
}

pub(crate) fn render(
    job: &ThreeDJob<'_>,
    [width, height]: [u32; 2],
    threads: usize,
) -> Result<FrameBuffer, CoreError> {
    let linear = job.render(threads).map_err(failed)?;
    let layout = FrameLayout::tight(PixelFormat::Rgba8, width, height).map_err(failed)?;
    let mut pixels = FrameBuffer::new(layout);
    fmn_frame::convert::rgba16f_to_rgba8(&linear, &mut pixels).map_err(failed)?;
    Ok(pixels)
}

// The shared Controls state machine and the cellular viewer use the same
// physical key codes. Never send a Windows virtual key as one of those codes.
fn key_code(key: Key) -> Option<u16> {
    Some(match key {
        Key::Space => KEY_SPACE,
        Key::Right => KEY_RIGHT,
        Key::Period => KEY_PERIOD,
        Key::Escape => KEY_ESCAPE,
        Key::Key0 => KEY_ZERO,
        Key::Key1 => KEY_DIGITS[0],
        Key::Key2 => KEY_DIGITS[1],
        Key::Key3 => KEY_DIGITS[2],
        Key::Key4 => KEY_DIGITS[3],
        Key::Key5 => KEY_DIGITS[4],
        Key::Key6 => KEY_DIGITS[5],
        Key::Key7 => KEY_DIGITS[6],
        Key::Key8 => KEY_DIGITS[7],
        Key::Key9 => KEY_DIGITS[8],
        Key::W => KEY_W,
        Key::R => KEY_R,
        Key::D => KEY_D,
        Key::F => KEY_F,
        Key::H => KEY_H,
        Key::C => KEY_C,
        Key::B => KEY_B,
        Key::S => KEY_S,
        Key::E => KEY_E,
        Key::X => KEY_X,
        Key::M => KEY_M,
        Key::I => KEY_I,
        Key::P => KEY_P,
        Key::K => KEY_K,
        Key::T => KEY_T,
        Key::G => KEY_G,
        Key::LeftBracket => KEY_LEFT_BRACKET,
        Key::RightBracket => KEY_RIGHT_BRACKET,
        Key::Minus => KEY_MINUS,
        Key::Equal => KEY_EQUAL,
        Key::Slash => KEY_SLASH,
        _ => return None,
    })
}

// A press and release may both arrive during one raster. Capture the Win32
// transitions in order, including modifiers, rather than sampling held keys.
#[derive(Default)]
struct Keys {
    down: Vec<Key>,
    pending: Vec<InputEvent>,
    dropped: u64,
}

impl Keys {
    fn modifiers(&self) -> Modifiers {
        let held = |left, right| self.down.contains(&left) || self.down.contains(&right);
        let ctrl = held(Key::LeftCtrl, Key::RightCtrl);
        Modifiers {
            shift: held(Key::LeftShift, Key::RightShift),
            control: ctrl,
            command: ctrl,
            option: held(Key::LeftAlt, Key::RightAlt),
            ..Modifiers::NONE
        }
    }
}

struct Keyboard(Rc<RefCell<Keys>>);

impl InputCallback for Keyboard {
    fn add_char(&mut self, _: u32) {}

    fn set_key_state(&mut self, key: Key, pressed: bool) {
        let mut keys = self.0.borrow_mut();
        let repeat = pressed && keys.down.contains(&key);
        if !pressed {
            keys.down.retain(|k| *k != key);
        } else if !repeat {
            keys.down.push(key);
        }
        if let Some(code) = key_code(key) {
            if keys.pending.len() >= INPUT_QUEUE_CAPACITY {
                keys.dropped += 1;
                return;
            }
            let modifiers = keys.modifiers();
            keys.pending.push(InputEvent::Key {
                code,
                pressed,
                repeat,
                text: String::new(),
                modifiers,
            });
        }
    }
}

pub(crate) struct Desktop {
    window: Window,
    keys: Rc<RefCell<Keys>>,
    pixels: Vec<u32>,
    size: Option<(usize, usize)>,
    focused: bool,
    primary: bool,
    pointer: Option<LogicalPoint>,
    pumped: bool,
}

impl std::fmt::Debug for Desktop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Desktop")
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl Desktop {
    pub(crate) fn open(title: &str, [w, h]: [u32; 2], resize: bool) -> Result<Self, CoreError> {
        if w == 0 || h == 0 || w > i32::MAX as u32 || h > i32::MAX as u32 {
            return Err(failed("invalid Windows client area"));
        }
        let mut window = Window::new(
            title,
            w as usize,
            h as usize,
            WindowOptions {
                resize,
                ..WindowOptions::default()
            },
        )
        .map_err(|error| CoreError::MissingCapability {
            capability: format!("Windows desktop: {error}"),
        })?;
        // Studio already paces the display independently of scientific time.
        window.set_target_fps(0);
        let keys = Rc::new(RefCell::new(Keys::default()));
        window.set_input_callback(Box::new(Keyboard(Rc::clone(&keys))));
        Ok(Self {
            window,
            keys,
            pixels: Vec::new(),
            size: None,
            focused: false,
            primary: false,
            pointer: None,
            pumped: false,
        })
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.keys.borrow().dropped
    }

    pub(crate) fn metrics(&self) -> SurfaceMetrics {
        let (w, h) = self.window.get_size();
        SurfaceMetrics {
            logical_width: w as f64,
            logical_height: h as f64,
            backing_scale: 1.0,
            drawable_width: w as u32,
            drawable_height: h as u32,
        }
    }

    pub(crate) fn poll(&mut self, events: &mut Vec<InputEvent>) -> PresentationState {
        // update_with_buffer also drains Win32 messages. A second update
        // would clear that pump's wheel deltas and key edges.
        if !std::mem::take(&mut self.pumped) {
            self.window.update();
        }
        if !self.window.is_open() {
            return PresentationState::Closed;
        }
        let size = self.window.get_size();
        let visible = size.0 != 0 && size.1 != 0;
        if visible && self.size != Some(size) {
            self.size = Some(size);
            events.push(InputEvent::Resized(self.metrics()));
        }
        let active = visible && self.window.is_active();
        if active != self.focused {
            self.focused = active;
            self.primary = false;
            self.pointer = None;
            events.push(if active {
                InputEvent::FocusGained
            } else {
                InputEvent::FocusLost
            });
        }
        if !active {
            let mut keys = self.keys.borrow_mut();
            keys.pending.clear();
            keys.down.clear();
            return if visible {
                PresentationState::Visible
            } else {
                PresentationState::Occluded
            };
        }
        let w = &self.window;
        let mut keys = self.keys.borrow_mut();
        events.append(&mut keys.pending);
        let modifiers = keys.modifiers();
        let held = ButtonSet::EMPTY.with(PointerButton::Primary);
        if let Some((x, y)) = w.get_mouse_pos(MouseMode::Discard) {
            let position = LogicalPoint {
                x: f64::from(x),
                y: f64::from(y),
            };
            if self.pointer != Some(position) {
                events.push(InputEvent::PointerMoved {
                    position,
                    buttons: if self.primary { held } else { ButtonSet::EMPTY },
                    modifiers,
                });
                self.pointer = Some(position);
            }
            let pressed = w.get_mouse_down(MouseButton::Left);
            if pressed != self.primary {
                events.push(InputEvent::Button {
                    button: PointerButton::Primary,
                    pressed,
                    position,
                    clicks: 1,
                    modifiers,
                });
                self.primary = pressed;
            }
            if let Some((dx, dy)) = w.get_scroll_wheel() {
                events.push(InputEvent::Scroll {
                    // minifb 0.28 reports Windows WHEEL_DELTA (120) multiplied by 0.1.
                    position,
                    unit: ScrollUnit::Lines,
                    delta: [f64::from(dx) / 12.0, f64::from(dy) / 12.0],
                    modifiers,
                });
            }
        } else if self.primary {
            events.push(InputEvent::PointerCaptureLost { released: held });
            self.primary = false;
        }
        PresentationState::Visible
    }

    pub(crate) fn present(
        &mut self,
        frame: &FrameBuffer,
        [width, height]: [u32; 2],
    ) -> Result<PresentOutcome, CoreError> {
        let n = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| failed("pixel count"))?;
        let (rgba, remainder) = frame.as_bytes().as_chunks::<4>();
        if rgba.len() != n || !remainder.is_empty() {
            return Err(failed("expected tight RGBA8 pixels"));
        }
        self.pixels.clear();
        self.pixels
            .try_reserve_exact(n)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "Windows client pixels",
                bytes: frame.as_bytes().len() as u64,
            })?;
        self.pixels.extend(
            rgba.iter()
                .map(|&[r, g, b, _]| u32::from_be_bytes([0, r, g, b])),
        );
        self.window
            .update_with_buffer(&self.pixels, width as usize, height as usize)
            .map_err(failed)?;
        self.pumped = true;
        Ok(PresentOutcome::Presented)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_tap_and_windows_repeat_reach_shared_controls_in_order() {
        let mut keyboard = Keyboard(Rc::default());
        let mut controls = Controls::new();
        for pressed in [true, true, false] {
            keyboard.set_key_state(Key::Space, pressed);
        }
        keyboard.set_key_state(Key::LeftCtrl, true);
        keyboard.set_key_state(Key::W, true);
        let intents: Vec<_> = keyboard
            .0
            .borrow()
            .pending
            .iter()
            .filter_map(|e| controls.apply(e))
            .collect();
        assert_eq!(intents, [Intent::Resume, Intent::Close]);
    }
}
