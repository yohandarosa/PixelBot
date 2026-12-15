import Foundation

@main
struct RunCheck {
    @MainActor static func main() async throws {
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
        print("Simulation start, progress and stop verified")
    }
}
