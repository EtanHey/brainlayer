"""Declarative layout contracts; no hosting view, window, logs or database."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "brain-bar/Sources/BrainBar"


def test_initial_status_menu_is_populated_before_appkit_can_open_it():
    source = (ROOT / "BrainBarStatusPopoverController.swift").read_text()
    setup = source.split("private func configureContextMenu() {", 1)[1].split("@objc private func openDashboard", 1)[0]
    assert "newMenuBuilder.populate(contextMenuForTesting)" in setup
    menu = (ROOT / "NewDesign/NDMenu.swift").read_text()
    assert "action: .settings" in menu
    assert "action: .quit" in menu


def test_shared_settings_has_no_design_or_old_menu_choice():
    source = (ROOT / "BrainBarSettingsView.swift").read_text()
    assert "designRow" not in source
    assert 'Picker("Design"' not in source
    assert "BrainBarNewMenu" not in source


def test_drive_state_is_after_spacer():
    source = (ROOT / "NewDesign/NDSettings.swift").read_text()
    row = source.split("row(Say.stageDrive) {", 1)[1].split("ND.hair", 1)[0]
    assert row.index("Spacer()") < row.index("Text(driveState)") < row.index("driveAction")


def test_backups_axis_draws_now_tick_at_shared_time_position():
    source = (ROOT / "NewDesign/NDPages.swift").read_text()
    axis = source.split("struct NDRailAxis:", 1)[1].split("struct NDLegendItem", 1)[0]
    assert "tick.hours == 0" in axis
    assert ".offset(x: x - 0.5" in axis


def test_older_run_label_drops_left_chevron():
    source = (ROOT / "NewDesign/NDVisuals.swift").read_text()
    older = source.split("if e.hours < -past {", 1)[1].split("if e.hours > ahead", 1)[0]
    assert "chevron(left: true" not in older


def test_frequency_uses_schedule_evidence():
    source = (ROOT / "NewDesign/NDPages.swift").read_text()
    assert "NDJobsPage.frequent.contains(lane.job)" not in source
    assert "input?.runsFrequently" in source
    inputs = (ROOT / "NewDesign/NDInputs.swift").read_text()
    assert "< 3600" in inputs


def test_next_run_hover_is_attached_at_ring():
    source = (ROOT / "NewDesign/NDVisuals.swift").read_text()
    rail = source.split("struct NDRail:", 1)[1].split("// MARK: Numbers", 1)[0]
    assert "event.kind == .next" in rail
    assert ".help(help)" in rail
    assert ".position(x: x(event.hours, geo.size.width), y: 7)" in rail


def test_new_settings_has_no_design_choice_or_switch_back_caption():
    settings = (ROOT / "NewDesign/NDSettings.swift").read_text()
    assert "row(Say.design)" not in settings
    assert "BrainBarDesign" not in settings
    assert "classicCaption" not in settings
    sentences = (ROOT / "BrainBarMenuSentences.swift").read_text()
    assert "You can switch back at any time." not in sentences


def test_activity_chart_has_one_labelled_axis_for_all_three_series():
    # w487 (Phase 20, owner's review of 1.6.23): a taller mark means a bigger number, so the two-chart, two-scale
    # gutter of w435 is gone. One axis: the full-height count at the top, named for "all three", and 0 at the baseline.
    source = (ROOT / "NewDesign/NDWindow.swift").read_text()
    gutter = source.split("ForEach(Self.scaleTicks(wave, known: known), id: \\.count) { tick in", 1)[1]
    gutter = gutter.split(".transaction", 1)[0]
    assert "Text(Self.tickLabel(tick, unit: unit))" in gutter
    assert ".frame(width: Self.gutter - 6, alignment: .leading)" in gutter
    assert ".position(x: (Self.gutter - 6) / 2, y: tick.y)" in gutter
    assert "Text(Say.activityAxisName)" in gutter
    assert "Self.chartName(" not in source
    assert "NDWaveform.sharedScale(wave)" in source
    sentences = (ROOT / "BrainBarMenuSentences.swift").read_text()
    assert 'static let activityAxisName = "all three"' in sentences


def test_old_design_preferences_cannot_select_another_design():
    source = (ROOT / "NewDesign/BrainBarDesign.swift").read_text()
    assert "static let defaultValue: BrainBarDesign = .new" in source
    assert "case classic" not in source
    assert "defaults.string(forKey:" not in source


def test_activity_header_stays_22_points_and_scale_leaves_the_legend():
    source = (ROOT / "NewDesign/NDWindow.swift").read_text()
    assert "static let headerHeight: CGFloat = 22" in source
    header = source.split("@ViewBuilder private func chart(", 1)[1].split(
        ".accessibilityElement(children: .combine)", 1
    )[0]
    assert ".lineLimit(1)" in header
    assert ".frame(height: Self.headerHeight)" in header
    legend = source.split("private func legend(color:", 1)[1].split("/// The hover readout", 1)[0]
    assert "VStack" not in legend
    # w435: the legend no longer repeats "up to N/min"; each chart's gutter says its scale.
    assert "scale" not in legend.split("{", 1)[0]
    assert "Text(scale)" not in legend


def test_queue_and_storage_help_does_not_promise_a_fixed_cadence():
    source = (ROOT / "BrainBarMenuSentences.swift").read_text()
    help_rows = source.split("static let jobHelp:", 1)[1].split("// Station popovers", 1)[0]
    for job in ("drain", "walCheckpoint"):
        purpose = re.search(rf'"{job}": "([^"]+)"', help_rows)
        assert purpose is not None
        assert not re.search(r"\b(?:every|daily|nightly|weekly)\b|\d{1,2}:\d{2}", purpose[1], re.I)
    pages = (ROOT / "NewDesign/NDPages.swift").read_text()
    assert "let purpose = Say.jobHelp[lane.job.rawValue]" in pages
    assert 'help: store.schedule.readsSchedules ? purpose ?? "" : Self.jobHelp(input,' in pages
    assert ".help(help)" in pages
    observed_help = pages.split("static func jobHelp(", 1)[1].split("return purpose +", 1)[0]
    assert "if input?.runsFrequently == true {\n            cadence = Say.runsEveryFewMinutes" in observed_help


def test_scale_wording_uses_slash_with_bucket_units():
    source = (ROOT / "BrainBarMenuSentences.swift").read_text()
    formatter = source.split("static func perSpan(", 1)[1].split("}", 1)[0]
    assert "/min" in formatter and "/\\(minutes) min" in formatter
    assert " per " not in formatter
    window = (ROOT / "NewDesign/NDWindow.swift").read_text()
    assert "let unit = Self.scaleUnit(wave, minutes: range.minutes)" in window
    assert "Say.perSpan(minutes: max(1, minutes / max(wave?.count ?? 1, 1)))" in window


def test_stored_design_regression_checks_new_menu_and_icon():
    source = (ROOT.parents[1] / "Tests/BrainBarTests/BrainBarNewDesignTests.swift").read_text()
    assert "testEveryStoredDesignShowsTheNewMenuAndIcon" in source
    assert "XCTAssertEqual(actual.image, expected.image)" in source
    assert "XCTAssertGreaterThanOrEqual(actual.hostedNew, 5)" in source


def test_outside_timeline_legend_matches_bare_age():
    source = (ROOT / "NewDesign/NDPages.swift").read_text()
    sample = source.split("NDLegendItem(words: Say.outsideTimeline)", 1)[1].split(".frame(height:", 1)[0]
    assert 'Text("6 d")' in sample
    assert 'Text("…")' not in sample


def test_retention_errors_cannot_be_housekeeping():
    source = (ROOT / "NewDesign/NDBackupHistory.swift").read_text()
    assert 'guard row["event"] == nil, row["attempted_at"] != nil else { continue }' not in source
    assert "case damage" in source
    assert 'row["error"]' in source
    producer = (ROOT.parents[2] / "src/brainlayer/jsonl_backup.py").read_text()
    assert 'report("jsonl-retention", result.get("local_retention_error"))' in producer
    notifications = (ROOT / "BrainBarFaultNotifications.swift").read_text()
    assert "next[id] = .init(id: id, title: message, causes: [cause])" in notifications


def test_invented_retention_error_stays_in_log_and_active_job_alert(tmp_path):
    import json

    from brainlayer import job_alerts, jsonl_backup

    message = "invented inventory unavailable"
    log = tmp_path / "invented-backup.log"
    alerts = tmp_path / "invented-alerts.json"
    jsonl_backup._retention_warning(log, message)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row == {"event": "local_retention_error", "error": message}
    assert job_alerts.report("jsonl-retention", row["error"], path=alerts, notify=lambda _: None)
    assert job_alerts.active_alerts(alerts)["jsonl-retention"] == message
