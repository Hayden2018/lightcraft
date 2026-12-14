//! Real library/tool panel moves preserve the selected tool and saved arrangement.
use craft::behavior::dock::{DockEdge, Node};
use egui::{Event, Modifiers, PointerButton, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use lightcraft_ui_egui::{LightcraftApp, Services, UiState, docking::Panel, state::RightPanel};
use serde_json::json;
use std::time::{Duration, Instant};

fn harness(state: Option<UiState>, width: f32, scale: f32) -> Harness<'static, LightcraftApp> {
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    // a headless host never gains the first-run tour: its modal would take the pointer the drags aim at
    app.headless_host = true;
    if let Some(state) = state {
        app.ui = state;
    } else {
        app.ui.left_panel = true;
        app.ui.right = RightPanel::Edit;
    }
    let mut h = Harness::builder()
        .with_size(vec2(width, 900.0))
        .with_pixels_per_point(scale)
        // the framework runtime (docking, keys, AccessKit) installs before the first pass, as the app's host does
        .with_context_setup(|ctx| LightcraftApp::new(lightcraft_engine::Session::new(), Services::default()).install_framework(ctx))
        .build_ui_state(
            |ui, app: &mut LightcraftApp| {
                app.logic(&ui.ctx().clone());
                app.ui(ui);
            },
            app,
        );
    h.run_steps(8);
    h
}

fn drag(h: &mut Harness<'_, LightcraftApp>, from: egui::Pos2, to: egui::Pos2) {
    h.event(Event::PointerMoved(from));
    h.run_steps(2);
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(2);
    for step in 1..=8 {
        h.event(Event::PointerMoved(from.lerp(to, step as f32 / 8.0)));
        h.run_steps(1);
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
}

fn settle_photo(h: &mut Harness<'_, LightcraftApp>) {
    let started = Instant::now();
    let mut quiet = 0;
    while quiet < 4 {
        if h.state().renderer.in_flight_without_prefetch() > 0 {
            h.state_mut().renderer.wait_for_worker(Duration::from_millis(250));
        }
        h.run_steps(1);
        // Neighbouring-photo prefetch does not contribute pixels to this capture.
        if h.state().renderer.in_flight_without_prefetch() == 0 && h.state().loupe_shown.is_some_and(|(_, source)| source == "render") {
            quiet += 1;
        } else {
            quiet = 0;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "the synthetic photo and panel thumbnails must finish rendering before capture: loupe {:?}, pending {:?}",
            h.state().loupe_shown,
            h.state().renderer.pending_slots()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn real_drag_float_close_reopen_and_state_reload_keep_photo_tool_mode() {
    let mut h = harness(None, 1400.0, 1.0);
    let source = h.get_by_role_and_label(egui::accesskit::Role::Tab, "Tools").rect().center();
    let target = h.get_by_role_and_label(egui::accesskit::Role::Tab, "Library").rect().center();
    drag(&mut h, source, target);
    assert_eq!(h.state().ui.docking.as_ref().unwrap().layout().location(&Panel::Tools).unwrap().anchor, Some(Panel::Library));
    h.get_by_role_and_label(egui::accesskit::Role::Tab, "Tools").click_button(PointerButton::Secondary);
    h.run_steps(3);
    // The framework dock's group menu: "Float" and "Close" rows.
    h.get_by_role_and_label(egui::accesskit::Role::MenuItem, "Float").click();
    h.run_steps(5);
    let rect = h.state().ui.docking.as_ref().unwrap().layout().floating.iter().find(|g| g.contains(&Panel::Tools)).unwrap().rect;
    h.get_by_role_and_label(egui::accesskit::Role::Tab, "Tools").click_button(PointerButton::Secondary);
    h.run_steps(3);
    h.get_by_role_and_label(egui::accesskit::Role::MenuItem, "Close").click();
    h.run_steps(4);
    assert_eq!(h.state().ui.right, RightPanel::None);
    h.state_mut().ui.right = RightPanel::Crop;
    h.run_steps(4);
    assert_eq!(h.state().ui.docking.as_ref().unwrap().layout().floating.iter().find(|g| g.contains(&Panel::Tools)).unwrap().rect, rect);
    let saved = serde_json::to_string(&h.state().ui).unwrap();
    let expected = serde_json::to_value(&h.state().ui.docking).unwrap();
    let mut reloaded = harness(Some(serde_json::from_str(&saved).unwrap()), 1400.0, 1.0);
    assert_eq!(serde_json::to_value(&reloaded.state().ui.docking).unwrap(), expected);
    assert_eq!(reloaded.state().ui.right, RightPanel::Crop);
    reloaded.state_mut().run("ui.dock", json!({"operation":"move","panel":"tools","target":"library","zone":"center"})).unwrap();
    reloaded.run_steps(4);
    assert_eq!(reloaded.state().ui.right, RightPanel::Crop);
    reloaded.state_mut().run("ui.dock", json!({"operation":"close","panel":"library"})).unwrap();
    reloaded.run_steps(3);
    assert!(!reloaded.state().ui.left_panel);
    assert_eq!(reloaded.state().ui.right, RightPanel::Crop);
}

#[test]
fn dragging_a_group_by_its_bar_moves_the_whole_group() {
    let mut h = harness(None, 1400.0, 1.0);
    h.state_mut().ui.presets = true;
    h.run_steps(4);
    h.state_mut().run("ui.dock", json!({"operation":"move","panel":"presets","target":"tools","zone":"center"})).unwrap();
    h.run_steps(6);
    // The framework names each group's drag bar "Move tab group"; the Tools and Presets group is the
    // one in the end dock, furthest from the window's start edge.
    let bar = h
        .query_all_by_label("Move tab group")
        .map(|node| node.rect())
        .max_by(|a, b| a.center().x.total_cmp(&b.center().x))
        .expect("the Tools and Presets group draws its drag bar");
    let target = h.get_by_role_and_label(egui::accesskit::Role::Tab, "Library").rect().center();
    drag(&mut h, bar.center(), target);
    let mut library = start_dock(&h).into_iter().flatten().find(|panels| panels.contains(&Panel::Library)).unwrap();
    library.sort_by_key(|panel| panel.id());
    assert_eq!(library, [Panel::Library, Panel::Presets, Panel::Tools], "both panels of the dragged group joined Library");
    assert_eq!(h.state().ui.right, RightPanel::Edit);
}

/// The start dock's columns from the window edge inwards, each as its groups' panels.
fn start_dock(h: &Harness<'_, LightcraftApp>) -> Vec<Vec<Vec<Panel>>> {
    let layout = h.state().ui.docking.as_ref().unwrap().layout();
    let mut nodes: Vec<_> = layout.root.iter().collect();
    while let Some(node) = nodes.pop() {
        match node {
            Node::Split { first, second, .. } => nodes.extend([&**first, &**second]),
            Node::Dock { side: DockEdge::Start, columns, .. } => {
                return columns.iter().map(|column| column.groups.iter().map(|group| group.panels.clone()).collect()).collect();
            }
            _ => {}
        }
    }
    Vec::new()
}

/// In a dock column, a group's top third stacks above it, its photo-side third adds a column
/// there and its middle joins its tabs.
#[test]
fn a_tab_dropped_on_a_dock_group_stacks_adds_a_column_or_joins_by_where_it_lands() {
    let cases: [(fn(egui::Rect) -> egui::Pos2, Vec<Vec<Vec<Panel>>>); 3] = [
        (|r| egui::pos2(r.center().x, r.top() + r.height() / 6.0), vec![vec![vec![Panel::Tools], vec![Panel::Library]]]),
        (|r| egui::pos2(r.right() - r.width() / 6.0, r.center().y), vec![vec![vec![Panel::Library]], vec![vec![Panel::Tools]]]),
        (|r| r.center(), vec![vec![vec![Panel::Library, Panel::Tools]]]),
    ];
    for (at, expected) in cases {
        let mut h = harness(None, 1400.0, 1.0);
        let library = h.state().widgets.iter().find(|(id, _)| id == "panel:left_panel").unwrap().1;
        let source = h.get_by_role_and_label(egui::accesskit::Role::Tab, "Tools").rect().center();
        drag(&mut h, source, at(library));
        assert_eq!(start_dock(&h), expected, "dropped at {:?} of {library:?}", at(library));
        lightcraft_ui_egui::docking::validate(h.state().ui.docking.as_ref().unwrap()).unwrap();
        assert_eq!(h.state().ui.right, RightPanel::Edit);
    }
}

#[test]
fn invalid_docking_requests_preserve_layout_and_selected_tool() {
    let mut h = harness(None, 1400.0, 1.0);
    let before = serde_json::to_value(&h.state().ui.docking).unwrap();
    for params in [
        json!({"operation":"close","panel":"canvas"}),
        json!({"operation":"move","panel":"tools","target":"canvas","zone":"center"}),
        json!({"operation":"float","panel":"tools","rect":[0,0,-1,100]}),
        json!({"operation":"move","panel":"unknown","target":"library","zone":"center"}),
    ] {
        assert!(h.state_mut().run("ui.dock", params).is_err());
        assert_eq!(serde_json::to_value(&h.state().ui.docking).unwrap(), before);
        assert_eq!(h.state().ui.right, RightPanel::Edit);
    }
}

#[test]
fn docking_renders_real_photo_panels_default_floating_and_redocked() {
    for width in [900.0, 1400.0] {
        for scale in [1.0, 2.0] {
            let mut h = harness(None, width, scale);
            for state in ["default", "floating", "redocked"] {
                if state == "floating" {
                    h.state_mut().run("ui.dock", json!({"operation":"float","panel":"tools","rect":[120,90,320,600]})).unwrap();
                } else if state == "redocked" {
                    h.state_mut().run("ui.dock", json!({"operation":"move","panel":"tools","target":"library","zone":"center"})).unwrap();
                }
                h.run_steps(8);
                settle_photo(&mut h);
                lightcraft_ui_egui::docking::validate(h.state().ui.docking.as_ref().unwrap()).unwrap();
                if let Ok(directory) = std::env::var("CRAFT_UI_DOCKING_DIR") {
                    std::fs::create_dir_all(&directory).unwrap();
                    h.render().unwrap().save(format!("{directory}/light-{width}-{scale}-{state}.png")).unwrap();
                }
            }
        }
    }
}

#[test]
fn presets_flyout_scrolls_with_wheel_and_scrollbar_drag() {
    let mut h = harness(None, 1400.0, 1.0);
    h.state_mut().ui.view = lightcraft_ui_egui::state::ViewMode::Detail;
    h.state_mut().run("panel.presets", json!({})).unwrap();
    h.run_steps(6);

    let collapse = craft::behavior::dock::Action::set_iconic(Panel::Presets, true);
    h.state_mut().run("ui.dock", json!({"action": collapse})).unwrap();
    h.run_steps(6);

    // Open the Presets flyout from the collapsed column's button (left of the tool rail button).
    let icon = h
        .query_all_by_role_and_label(egui::accesskit::Role::Button, "Presets")
        .map(|node| node.rect())
        .min_by(|a, b| a.left().total_cmp(&b.left()))
        .expect("collapsed Presets column button");
    let icon_pos = icon.center();
    h.event(Event::PointerMoved(icon_pos));
    h.run_steps(2);
    h.event(Event::PointerButton { pos: icon_pos, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: icon_pos, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(6);

    let preset_rows = |h: &Harness<'_, LightcraftApp>| -> Vec<(String, egui::Rect)> {
        h.state().widgets.iter().filter(|(id, _)| id.starts_with("preset:")).cloned().collect()
    };
    let initial = preset_rows(&h);
    let (first_id, first_rect) = initial.first().cloned().expect("visible preset row in flyout");

    // 1. Mouse wheel scrolls the flyout rather than being reset to 0 by a measuring pass.
    let wheel_pos = first_rect.center();
    h.event(Event::PointerMoved(wheel_pos));
    h.run_steps(2);
    h.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, -3.0),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
        source: egui::MouseWheelSource::Wheel,
    });
    h.run_steps(10);
    let after_wheel = preset_rows(&h);
    assert!(!after_wheel.is_empty(), "preset rows stay visible after wheel scrolling");
    let moved_by_wheel = after_wheel.iter().find(|(id, _)| *id == first_id).is_none_or(|(_, rect)| rect.top() < first_rect.top() - 20.0);
    assert!(moved_by_wheel, "mouse wheel must scroll the Presets flyout: before={first_rect:?}, after={:?}", after_wheel.first());

    // 2. Dragging the scrollbar thumb scrolls further and never poisons offset to NaN.
    let bar = h
        .query_all_by_role(egui::accesskit::Role::ScrollBar)
        .map(|node| node.rect())
        .find(|rect| rect.height() > rect.width() && (rect.right() - first_rect.right()).abs() < 25.0 && rect.bottom() > first_rect.top())
        .expect("Presets flyout vertical scrollbar");
    let before_drag_first = after_wheel.first().cloned().expect("row before scrollbar drag");
    drag(&mut h, egui::pos2(bar.center().x, bar.top() + 20.0), egui::pos2(bar.center().x, bar.bottom() - 20.0));
    let after_drag = preset_rows(&h);
    assert!(!after_drag.is_empty(), "dragging the scrollbar must not make preset rows disappear");
    assert!(after_drag.iter().all(|(_, rect)| rect.is_finite()), "all preset row rects must stay finite");
    let moved_by_drag =
        after_drag.iter().find(|(id, _)| *id == before_drag_first.0).is_none_or(|(_, rect)| rect.top() < before_drag_first.1.top() - 20.0);
    assert!(moved_by_drag, "dragging the scrollbar must scroll the Presets flyout further");
}
