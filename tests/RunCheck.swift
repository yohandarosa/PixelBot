import Foundation

@main
struct RunCheck {
    @MainActor static func main() async throws {
        precondition(Run.Policy.s.title == "PixelNet S")
        precondition(Run.Policy.m.title == "PixelNet M")
        precondition(Run.Policy.l.title == "PixelNet L")
        let cutoff = PlacementVerification.cutoff
        precondition(cutoff(10, 10.1, 10.18, 0) == 10.1)
        precondition(cutoff(10, 10.1, 11, 0) == 10.85)
        precondition(cutoff(10, 12.9, 13, 0) == nil)
        precondition(cutoff(10, 10.1, 10.18, 4) == nil)
        let viewport = Viewport(left: 0, top: 65, width: 1280, height: 590)
        let size = CGSize(width: 852, height: 393)
        precondition(viewport.position(CGPoint(x: 0, y: 65), in: size) == .zero)
        precondition(viewport.position(CGPoint(x: 1279, y: 654), in: size) == CGPoint(x: 852, y: 393))
        let run = Run()
        run.start()
        try await Task.sleep(for: .milliseconds(800))
        precondition(run.running && (run.latest?.step ?? 0) >= 2 && !run.armed)
        run.stop()
        let count = run.latest?.step
        try await Task.sleep(for: .milliseconds(450))
        precondition(!run.running && run.latest?.step == count)
        run.start()
        try await Task.sleep(for: .milliseconds(50))
        var previous = run.latest!
        previous.grid = Array(repeating: [2, 0, 0, 0], count: 4)
        precondition(previous.blockBoard == nil)
        run.selectGame("laya")
        run.latest = previous
        run.displayedGrid = previous.grid
        run.armed = true
        run.scoreGained = 188
        run.selectGame("blocks")
        precondition(!run.armed && !run.running && run.mode == "blocks")
        precondition(run.latest == nil && run.displayedGrid == nil && run.scoreGained == 0)
        previous.grid = Array(repeating: Array(repeating: 0, count: 8), count: 8)
        precondition(previous.blockBoard != nil)
        previous.grid?[7] = []
        precondition(previous.blockBoard == nil)
        run.latest = previous
        run.selectGame("laya")
        try await Task.sleep(for: .milliseconds(400))
        precondition(run.latest == nil && run.status == "Ready" && !run.running)
        print("Simulation, cancellation and game switching verified")
    }
}
