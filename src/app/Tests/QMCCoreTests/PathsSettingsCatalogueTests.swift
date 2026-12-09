import XCTest
@testable import QMCCore

final class PathsSettingsCatalogueTests: XCTestCase {
    func testStandardPathAndOverride() {
        let home = URL(fileURLWithPath: "/Users/someone")
        XCTAssertEqual(Paths.standard(homeDirectory: home, environment: [:]).root.path,
                       "/Users/someone/Library/Application Support/com.exalandru.qmc")
        let p = Paths.standard(homeDirectory: home, environment: ["QMC_DATA_ROOT": "/tmp/qmc-x"])
        XCTAssertEqual(p.root.path, "/tmp/qmc-x")
        XCTAssertEqual(p.databaseURL.path, "/tmp/qmc-x/library.sqlite")
        XCTAssertEqual(p.audioURL(takeID: "t1").path, "/tmp/qmc-x/audio/t1.wav")
        XCTAssertEqual(p.peaksURL(takeID: "t1").path, "/tmp/qmc-x/peaks/t1.json")
        XCTAssertEqual(p.settingsURL.path, "/tmp/qmc-x/settings.json")
        XCTAssertEqual(p.logsDir.path, "/tmp/qmc-x/logs")
        XCTAssertEqual(Paths.standard(homeDirectory: home, environment: ["QMC_DATA_ROOT": "  "]).root.lastPathComponent,
                       "com.exalandru.qmc")
    }

    func testSettingsRoundTripDefaultsAndDamage() throws {
        let dir = try Support.tempDir()
        let url = dir.appendingPathComponent("settings.json")
        XCTAssertEqual(Settings.load(from: url), Settings())  // missing file
        var s = Settings()
        s.defaultFormat = .flac
        s.idleUnloadSeconds = 90
        try s.save(to: url)
        XCTAssertEqual(Settings.load(from: url), s)
        // keys of the pre-store installer (models folder, rewriter flag, HF cache) are ignored: models live in the shared store
        try Data(#"{"defaultFormat":"flac","modelsFolder":"/old","rewriterInstalled":true,"localHFCache":"/hf"}"#.utf8).write(to: url)
        XCTAssertEqual(Settings.load(from: url), Settings(defaultFormat: .flac))
        let saved = String(decoding: try { try Settings.load(from: url).save(to: url); return try Data(contentsOf: url) }(), as: UTF8.self)
        for k in ["modelsFolder", "rewriterInstalled", "localHFCache"] { XCTAssertFalse(saved.contains(k), k) }
        // unknown keys ignored, missing keys defaulted, bad enum value falls back
        try Data(#"{"defaultFormat":"mp3","future":1}"#.utf8).write(to: url)
        XCTAssertEqual(Settings.load(from: url).defaultFormat, .wav)
        try Data("not json".utf8).write(to: url)
        XCTAssertEqual(Settings.load(from: url), Settings())
    }

    // MARK: Catalogue

    func testCatalogueDefaultsMatch03ParamSpecs() throws {
        let sft = try XCTUnwrap(Catalogue.variant(.acestep, "sft"))
        XCTAssertEqual(sft.defaults["steps"], .int(32))
        XCTAssertEqual(sft.defaults["guidance"], .double(4))
        XCTAssertEqual(sft.defaults["shift"], .double(3))
        XCTAssertEqual(sft.defaults["planner"], .bool(true))
        XCTAssertEqual(sft.defaults["plannerTemperature"], .double(0.85))
        let turbo = try XCTUnwrap(Catalogue.variant(.acestep, "turbo"))
        XCTAssertEqual(turbo.defaults["steps"], .int(8))
        XCTAssertNil(turbo.defaults["guidance"], "Turbo has no guidance")
        XCTAssertFalse(turbo.controls.contains { $0.key == "guidance" })
        XCTAssertEqual(Catalogue.variant(.stableaudio3, "medium")?.maxDuration, 380)
        XCTAssertEqual(Catalogue.variant(.heartmula, "happy-new-year")?.maxDuration, 360)
        XCTAssertEqual(Catalogue.variant(.minimax3, "music-3")?.defaults["lmCfg"], .double(1.5))
        XCTAssertEqual(Catalogue.variant(.minimax3, "music-3")?.defaults["ditCfg"], .double(1.7))
        XCTAssertEqual(Catalogue.info(.acestep).defaultVariant.id, "sft")
    }

    func testCapabilityFieldsAndInstrumentalOnly() {
        XCTAssertTrue(Catalogue.info(.stableaudio3).instrumentalOnly)
        XCTAssertFalse(Catalogue.info(.acestep).instrumentalOnly)
        XCTAssertEqual(Catalogue.info(.stableaudio3).fields, [.bpm, .key, .duration])
        XCTAssertEqual(Catalogue.info(.heartmula).fields, [.lyrics, .instrumental, .duration])
        XCTAssertFalse(Catalogue.info(.heartmula).fields.contains(.bpm))
        XCTAssertTrue(Catalogue.info(.acestep).fields.contains(.timeSignature))
    }

    func testStoreModelsOfEveryVariant() throws {
        XCTAssertEqual(StoreModels.ids(family: .acestep, variant: "turbo"), ["acestep-15-xl-turbo"])
        XCTAssertEqual(StoreModels.ids(family: .acestep, variant: "sft"), ["acestep-15-xl-sft"])
        XCTAssertEqual(StoreModels.ids(family: .stableaudio3, variant: "medium"), ["sa3-medium"])
        XCTAssertEqual(StoreModels.ids(family: .heartmula, variant: "happy-new-year"), ["heartmula-3b", "heartmula-tokenizer"])
        XCTAssertEqual(StoreModels.ids(family: .minimax3, variant: "music-3"), ["minimax-music3-gguf"])
        // with turbo installed, SFT misses its own model (the shared parts are inside each model)
        XCTAssertEqual(Catalogue.missingModels(family: .acestep, variant: "sft", installed: ["acestep-15-xl-turbo"]), ["acestep-15-xl-sft"])
        XCTAssertEqual(Catalogue.missingModels(family: .heartmula, variant: "happy-new-year", installed: ["heartmula-3b"]), ["heartmula-tokenizer"])
    }

    func testValidateSaysWhatIsMissing() {
        // empty prompt
        var p = Catalogue.validate(Support.draft(prompt: "  "))
        XCTAssertEqual(p.map(\.code), [.emptyPrompt])
        XCTAssertEqual(p[0].message, "Write a description first")
        XCTAssertEqual(Catalogue.validate(Support.draft(.heartmula, variant: nil, prompt: "")).first?.message,
                       "Write some tags first")
        // ACE-Step with lyrics only is fine; instrumental with only lyrics is not
        XCTAssertEqual(Catalogue.validate(Support.draft(prompt: "", lyrics: "[Verse] la")), [])
        var d = Support.draft(prompt: "", lyrics: "[Verse] la"); d.instrumental = true
        XCTAssertEqual(Catalogue.validate(d).map(\.code), [.emptyPrompt])
        // range checks
        d = Support.draft(); d.bpm = 400; d.key = "H minor"; d.timeSignature = 5; d.duration = 5; d.takes = 9
        p = Catalogue.validate(d)
        XCTAssertEqual(Set(p.map(\.code)), [.bpmOutOfRange, .badKey, .badTimeSignature, .durationTooShort, .badTakes])
        d = Support.draft(.stableaudio3, variant: "medium"); d.duration = 400
        XCTAssertEqual(Catalogue.validate(d).map(\.code), [.durationTooLong])
        XCTAssertEqual(Catalogue.validate(d).first?.message, "Medium makes up to 6:20.")
        // fields the family cannot use are kept and not checked
        d = Support.draft(.stableaudio3, variant: "medium"); d.lyrics = String(repeating: "x", count: 9000); d.timeSignature = 5
        XCTAssertEqual(Catalogue.validate(d), [])
        // params
        d = Support.draft(.acestep, variant: "turbo"); d.params = ["guidance": .double(4), "steps": .int(500)]
        XCTAssertEqual(Set(Catalogue.validate(d).map(\.code)), [.unknownParam, .paramOutOfRange])
        // unknown variant
        XCTAssertEqual(Catalogue.validate(Support.draft(.acestep, variant: "base")).map(\.code), [.unknownVariant])
        // model missing
        let m = Catalogue.validate(Support.draft(.acestep, variant: "sft"), installed: ["acestep-15-xl-turbo"])
        XCTAssertEqual(m.map(\.code), [.modelMissing])
        XCTAssertEqual(m[0].message, "Download ACE-Step 1.5 XL XL SFT…")
        XCTAssertEqual(Catalogue.validate(Support.draft(.acestep, variant: "sft"), installed: ["acestep-15-xl-sft"]), [])
    }

    func testSettingsSummaryAndDisplayHelpers() throws {
        let sft = try XCTUnwrap(Catalogue.variant(.acestep, "sft"))
        XCTAssertEqual(Catalogue.settingsSummary(variant: sft, params: [:], randomSeed: true),
                       "32 steps · guidance 4 · planner on · random seed")
        let turbo = try XCTUnwrap(Catalogue.variant(.acestep, "turbo"))
        XCTAssertEqual(Catalogue.settingsSummary(variant: turbo, params: ["planner": .bool(false)], randomSeed: false),
                       "8 steps · planner off · fixed seed")
        XCTAssertEqual(Catalogue.clock(380), "6:20")
        XCTAssertEqual(Display.titleOf(prompt: "Global Metadata\nBasic Attributes: bpm is 100. Synthwave.\nMore"),
                       "bpm is 100. Synthwave.")
        XCTAssertEqual(Display.titleOf(prompt: "  first line\nsecond"), "first line")
        XCTAssertEqual(Display.titleOf(prompt: ""), "Lyrics only")
        XCTAssertEqual(Display.titleOf(prompt: String(repeating: "a", count: 200)).count, 108)
        // cover hues for seed 0 and a known seed, computed with the 0.3 formula (JS Math.imul)
        XCTAssertEqual(Display.coverHues(seed: 0).a, 0)
        let h = Display.coverHues(seed: 350366656)
        // imul(350366656, 2654435761) as int32, abs, >>>0
        let product = Int32(truncatingIfNeeded: Int64(350366656) * 2654435761)
        let n = UInt32(abs(Int64(product)))
        XCTAssertEqual(h.a, Int(n % 360))
        let req = ComposeRequest(projectID: "p", family: .acestep, variant: "sft", prompt: "x")
        XCTAssertNil(Display.lyricsOf(request: req, take: nil))
        var take = Take(requestID: req.id, index: 0, seed: 1); take.meta = ["lyrics": .string("[Verse]\nla")]
        XCTAssertEqual(Display.lyricsOf(request: req, take: take)?.written, true)
        take.meta = ["lyrics": .string("[Instrumental]")]
        XCTAssertNil(Display.lyricsOf(request: req, take: take))
    }

    // MARK: P3b: data drawn in the mockups

    func testPickerGroupOrderAndSpeedNoteAndHeartMuLaSize() {
        XCTAssertEqual(Catalogue.families.map(\.family), [.acestep, .minimax3, .stableaudio3, .heartmula],
                       "picker groups as drawn: ACE-Step, MiniMax, Stable Audio 3, HeartMuLa")
        XCTAssertEqual(Catalogue.variant(.minimax3, "music-3")?.speedNote, "slow (~6× real time)")
        XCTAssertNil(Catalogue.variant(.acestep, "sft")?.speedNote)
        let heart = Catalogue.variant(.heartmula, "happy-new-year")!
        XCTAssertEqual(heart.id, "happy-new-year")
        // the size is the store's: the Models sheet shows the catalogue's bytes (`ModelSource.downloadBytes`), not a table of this app
    }

    func testMeasuredMemoryOfTheFamilies() {
        XCTAssertEqual(Catalogue.variant(.acestep, "sft")?.memoryGB[8], 12.99, "measured peak footprint (tools/bench/footprints-acestep.json)")
        XCTAssertEqual(Catalogue.variant(.acestep, "sft")?.memoryMeasured, true)
    }

    func testStageWordsAndQueueEstimateWording() {
        XCTAssertEqual(["plan", "encode", "diffuse", "decode"].map { Display.stageLabel($0) }, ["Planning", "Encoding", "Diffusion", "Decoding"])
        XCTAssertEqual(Display.stageLabel(nil), "Starting")
        XCTAssertEqual(Display.stageLabel("load"), "Load")
        XCTAssertEqual(Display.queueEstimate(seconds: 5), "est. < 1 min")
        XCTAssertEqual(Display.queueEstimate(seconds: 29.9), "est. < 1 min")
        XCTAssertEqual(Display.queueEstimate(seconds: 30), "est. 1 min")
        XCTAssertEqual(Display.queueEstimate(seconds: 60), "est. 1 min")
        XCTAssertEqual(Display.queueEstimate(seconds: 61), "est. 2 min", "minutes are rounded up")
        XCTAssertEqual(Display.queueEstimate(seconds: 82), "est. 2 min")
    }
}
