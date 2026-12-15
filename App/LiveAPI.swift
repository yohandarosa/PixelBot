import Foundation

/// JPEG data is encoded only for requested observations, never for every mirror update.
enum LiveAPI {
    enum BoardError: Error { case unreadable(String) }
    struct Start: Decodable { let run: String }
    private struct TaskRequest: Encodable { let armed: Bool; let mode: String }
    private struct Observation: Encodable {
        let model: String?
        let run: String
        let current: Data
        let received, age: Double
    }
    private struct Approval: Encodable {
        let ticket: String
        let current: Data
        let received, age: Double
    }
    private struct Check: Encodable { let run: String; let current: Data; let received: Double; let lookahead: Bool?; let model: String? }
    struct Verification: Decodable {
        let nextStep: Step?
        let changed: Bool
        let unsettled: Bool?
        let scoreGained: Int?
        let grid: [[Int]]?
    }
    private struct Receipt: Decodable { let sent: Bool }

    static func start(armed: Bool, mode: String) async throws -> Start {
        try await post("start", TaskRequest(armed: armed, mode: mode))
    }

    static func predict(_ run: String, _ sample: StreamSample, model: String?) async throws -> Step {
        let frame = sample.frame
        return try await post("step", Observation(
            model: model, run: run, current: frame.jpeg, received: frame.received,
            age: ProcessInfo.processInfo.systemUptime - frame.received
        ))
    }

    static func commit(_ ticket: String, _ frame: CameraFrame) async throws {
        let receipt: Receipt = try await post("commit", Approval(
            ticket: ticket, current: frame.jpeg, received: frame.received,
            age: ProcessInfo.processInfo.systemUptime - frame.received
        ))
        guard receipt.sent else { throw URLError(.badServerResponse) }
    }

    static func verify(_ run: String, _ frame: CameraFrame, lookahead: Bool = false, model: String? = nil) async throws -> Verification {
        try await post("verify", Check(
            run: run, current: frame.jpeg, received: frame.received, lookahead: lookahead ? true : nil, model: model
        ))
    }

    private static func post<Body: Encodable, Reply: Decodable>(_ path: String, _ payload: Body) async throws -> Reply {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:8766/" + path)!)
        request.httpMethod = "POST"
        request.timeoutInterval = 180
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(payload)
        try Task.checkCancellation()
        let (data, response) = try await URLSession.shared.data(for: request)
        if (response as? HTTPURLResponse)?.statusCode == 409 {
            throw BoardError.unreadable(String(decoding: data, as: UTF8.self))
        }
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw NSError(domain: "PixelBot", code: 1, userInfo: [
                NSLocalizedDescriptionKey: String(decoding: data, as: UTF8.self)
            ])
        }
        return try JSONDecoder().decode(Reply.self, from: data)
    }
}
