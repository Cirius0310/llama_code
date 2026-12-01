//! The password card: the model's interactive command asks for a password
//! (`pty::Secret::Asking`), so the user types it here. It goes straight to the
//! command (`Pty::send_secret`), never into the conversation; the model's call
//! waits meanwhile and then sees only what the command printed after it.

use std::time::Duration;

use dioxus::prelude::*;

use super::icons::Icon;
use super::state::use_app;
use super::widgets::set_input_value;
use crate::pty;

#[component]
pub fn SecretCard() -> Element {
    let app = use_app();
    let mut rev = use_signal(|| 0u64);
    use_future(move || async move {
        let mut rx = pty::subscribe_secrets();
        while rx.changed().await.is_ok() {
            *rev.write() += 1;
        }
    });
    let _ = rev.read();
    let mut secret = use_signal(String::new);
    let owner = (app.session_id)();
    let Some(p) = pty::asking_secret(&owner).into_iter().next() else {
        return rsx! {};
    };
    let command = p.task.command.clone();
    let screen = p.tail_text(6);
    let id = p.task.id.clone();
    let send = {
        let p = p.clone();
        move || {
            let s = std::mem::take(&mut *secret.write());
            set_input_value("secret-input", "");
            p.send_secret(&s);
        }
    };
    let skip = {
        let p = p.clone();
        move |_| p.skip_secret()
    };
    let stop = {
        let p = p.clone();
        move |_| {
            p.skip_secret();
            p.task.request_stop();
        }
    };
    rsx! {
        div { class: "perm-card secret-card", key: "{id}",
            div { class: "perm-head",
                Icon { name: "lock", size: 17 }
                span { class: "perm-q", "The command asks for a password" }
            }
            div { class: "perm-desc", "{command}" }
            if !screen.is_empty() { div { class: "code-block perm-screen", pre { "{screen}" } } }
            div { class: "secret-note", "It goes to the command only: the model doesn't see it, and it isn't saved." }
            div { class: "perm-actions",
                input { class: "perm-input secret-input", id: "secret-input", r#type: "password",
                    autocomplete: "off", placeholder: "Password",
                    onmounted: move |e| async move {
                        // Focus once the card is on screen.
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        let _ = e.data().set_focus(true).await;
                    },
                    oninput: move |e| secret.set(e.value()),
                    onkeydown: {
                        let mut send = send.clone();
                        move |e: KeyboardEvent| if e.key() == Key::Enter { send() }
                    },
                }
                button { class: "btn", title: "Stop the command", onclick: stop, "Stop command" }
                button { class: "btn", title: "Don't type it; the model hears the command asks for a password", onclick: skip, "Skip" }
                button { class: "btn primary", onclick: { let mut send = send.clone(); move |_| send() }, "Send" }
            }
        }
    }
}
