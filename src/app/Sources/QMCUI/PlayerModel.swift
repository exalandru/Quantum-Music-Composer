import AVFoundation
import AppKit
import Foundation
import Observation
import QMCCore

/// The one global player (a single `AVAudioPlayer`): one take at a time, loop, volume, seek.
@MainActor
@Observable
public final class PlayerModel: NSObject, AVAudioPlayerDelegate {
    public private(set) var take: Take?
    public private(set) var request: ComposeRequest?
    public private(set) var projectTitle = ""
    public private(set) var url: URL?
    public private(set) var isPlaying = false
    public private(set) var position: Double = 0
    public private(set) var duration: Double = 0
    public private(set) var failed = false
    public var loop = false { didSet { player?.numberOfLoops = loop ? -1 : 0 } }
    public var volume: Double = 0.8 { didSet { applyVolume() } }
    /// 0 in the verify tool, so a capture does not play music out loud.
    public var outputGain: Double = 1 { didSet { applyVolume() } }
    /// The takes the previous/next buttons walk through, in feed order (set by the model).
    public var playlist: [Take] = []
    public var onNeedURL: ((Take) -> URL?)?
    public var onNavigate: ((Take) -> Void)?

    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var timer: Timer?

    public var isLoaded: Bool { take != nil }

    private func applyVolume() { player?.volume = Float(volume * outputGain) }

    /// Loads a take (replacing the current one). `autoplay` starts it.
    public func load(take: Take, request: ComposeRequest?, projectTitle: String, url: URL, autoplay: Bool) {
        stopTimer()
        player?.stop()
        player = nil
        self.take = take
        self.request = request
        self.projectTitle = projectTitle
        self.url = url
        position = 0
        failed = false
        isPlaying = false
        do {
            let p = try AVAudioPlayer(contentsOf: url)
            p.delegate = self
            p.numberOfLoops = loop ? -1 : 0
            p.volume = Float(volume * outputGain)
            p.prepareToPlay()
            player = p
            duration = p.duration
            if autoplay { play() }
        } catch {
            failed = true
            duration = take.duration ?? 0
        }
    }

    public func play() {
        guard let p = player else { return }
        isPlaying = p.play() || p.isPlaying
        if isPlaying { startTimer() }
    }

    public func pause() {
        player?.pause()
        isPlaying = false
        stopTimer()
        syncPosition()
    }

    public func toggle() { isPlaying ? pause() : play() }

    /// `fraction` of the take's length.
    public func seek(fraction: Double) {
        guard let p = player else { return }
        p.currentTime = min(max(0, fraction), 1) * p.duration
        syncPosition()
    }

    public func seek(by seconds: Double) {
        guard let p = player else { return }
        p.currentTime = min(max(0, p.currentTime + seconds), p.duration)
        syncPosition()
    }

    public func close() {
        stopTimer()
        player?.stop()
        player = nil
        take = nil
        request = nil
        url = nil
        isPlaying = false
        position = 0
        duration = 0
    }

    public func next() { step(+1) }
    public func previous() {
        // Past the first seconds, previous restarts the take, as every player does.
        if position > 3 { seek(fraction: 0); return }
        step(-1)
    }

    private func step(_ d: Int) {
        guard let t = take, let i = playlist.firstIndex(where: { $0.id == t.id }) else { return }
        let j = i + d
        guard playlist.indices.contains(j) else { return }
        onNavigate?(playlist[j])
    }

    private func syncPosition() { if let p = player { position = p.currentTime } }
    private func startTimer() {
        stopTimer()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.syncPosition() }
        }
    }
    private func stopTimer() { timer?.invalidate(); timer = nil }

    nonisolated public func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in
            self.isPlaying = false
            self.position = 0
            self.stopTimer()
        }
    }
}

/// Keyboard rules of the player, separate from AppKit events so they can be tested.
public enum PlayerKeys {
    /// Space toggles the player unless the user is typing: a text field, its field editor, a text view.
    public static func spaceToggles(firstResponder: NSResponder?) -> Bool {
        guard let r = firstResponder else { return true }
        if r is NSText || r is NSTextField || r is NSTextInputClient { return false }
        return true
    }
}
