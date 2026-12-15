import Foundation
import ImageIO
import Network

struct CameraFrame: Sendable {
    let jpeg: Data
    let received: TimeInterval
    let assemblyMS: Double

    func decode() -> CGImage? {
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil) else { return nil }
        let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        return CGImageSourceCreateImageAtIndex(source, 0, options)
    }
}

/// WDA sends multipart JPEG with a Content-Length on each part.
/// Network callbacks can split a header, split a JPEG or combine multiple frames.
struct MJPEGParser {
    private static let separator = Data("\r\n\r\n".utf8)
    private var buffer = Data()
    private var length: Int?
    private var started: TimeInterval?

    mutating func receive(_ data: Data, at now: TimeInterval) throws -> [CameraFrame] {
        buffer.append(data)
        var frames: [CameraFrame] = []
        while !buffer.isEmpty {
            if length == nil {
                while buffer.first == 13 || buffer.first == 10 { buffer.removeFirst() }
                guard !buffer.isEmpty else { break }
                if started == nil { started = now }
                guard let end = buffer.range(of: Self.separator) else {
                    if buffer.count > 8192 { throw URLError(.cannotParseResponse) }
                    break
                }
                let lines = String(decoding: buffer[..<end.lowerBound], as: UTF8.self)
                    .lowercased().components(separatedBy: "\r\n")
                guard lines.first?.hasPrefix("--") == true,
                      let field = lines.first(where: { $0.hasPrefix("content-length:") }),
                      let count = Int(field.dropFirst(15).trimmingCharacters(in: .whitespaces)),
                      (4...8_388_608).contains(count) else { throw URLError(.cannotParseResponse) }
                length = count
                buffer.removeSubrange(..<end.upperBound)
            }
            guard let count = length, buffer.count >= count, let started else { break }
            let jpeg = Data(buffer.prefix(count))
            guard jpeg.starts(with: [255, 216]), jpeg.suffix(2).elementsEqual([255, 217]) else {
                throw URLError(.cannotDecodeContentData)
            }
            frames.append(CameraFrame(jpeg: jpeg, received: now, assemblyMS: (now - started) * 1000))
            buffer.removeFirst(count)
            length = nil
            self.started = nil
        }
        return frames
    }
}

struct StreamSample: Sendable {
    let frame: CameraFrame
    let count: Int
    let fps: Double
    let intervalMS: Double?
    let firstFrameMS: Double
}

/// Keep only timestamps for the FPS window. The mirror consumes the latest JPEG.
struct FrameWindow {
    let started: TimeInterval
    private(set) var arrivals: [TimeInterval] = []
    private var count = 0
    private var first: TimeInterval?

    mutating func append(_ frame: CameraFrame) -> StreamSample {
        let now = frame.received
        let interval = arrivals.last.map { (now - $0) * 1000 }
        if first == nil { first = now }
        count += 1
        arrivals.append(now)
        while let oldest = arrivals.first, now - oldest > 2 || arrivals.count > 60 {
            arrivals.removeFirst()
        }
        let span = now - (arrivals.first ?? now)
        return StreamSample(frame: frame, count: count,
                            fps: span > 0 ? Double(arrivals.count - 1) / span : 0,
                            intervalMS: interval, firstFrameMS: ((first ?? now) - started) * 1000)
    }
}

struct StreamFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// WDA serves an HTTP/1.0 body until disconnect. Parse the outer header once,
/// leaving all multipart boundaries intact for MJPEGParser.
struct WDAResponse {
    private var header = Data()
    private var parser = MJPEGParser()
    private(set) var accepted = false

    mutating func receive(_ data: Data, at now: TimeInterval) throws -> [CameraFrame] {
        if accepted { return try parser.receive(data, at: now) }
        header.append(data)
        guard let end = header.range(of: Data("\r\n\r\n".utf8)) else {
            guard header.count <= 16384 else { throw StreamFailure("Oversized HTTP header on port 9100") }
            return []
        }
        let lines = String(decoding: header[..<end.lowerBound], as: UTF8.self)
            .components(separatedBy: "\r\n")
        let status = lines.first ?? ""
        let type = lines.first { $0.lowercased().hasPrefix("content-type:") } ?? "missing Content-Type"
        let mime = type.dropFirst(13).prefix { $0 != ";" }.trimmingCharacters(in: .whitespaces)
        guard status.hasPrefix("HTTP/"), status.split(separator: " ").dropFirst().first == "200",
              mime.lowercased() == "multipart/x-mixed-replace" else {
            throw StreamFailure("Unexpected response on port 9100: \(status.prefix(100)), \(type.prefix(120))")
        }
        accepted = true
        defer { header = Data() }
        return try parser.receive(Data(header[end.upperBound...]), at: now)
    }
}

/// All mutable transport and parser state lives on one serial queue.
final class MJPEGStream: @unchecked Sendable {
    typealias Samples = AsyncThrowingStream<StreamSample, Error>
    private let queue = DispatchQueue(label: "PixelBot.MJPEG")
    private let connection = NWConnection(host: "127.0.0.1", port: 9100, using: .tcp)
    private let output: Samples.Continuation
    private var response = WDAResponse()
    private var window = FrameWindow(started: ProcessInfo.processInfo.systemUptime)
    private var timeout: DispatchSourceTimer?
    private var stopped = false

    private init(_ output: Samples.Continuation) { self.output = output }

    static func connect() -> Samples {
        Samples(bufferingPolicy: .bufferingNewest(1)) { output in
            let stream = MJPEGStream(output)
            output.onTermination = { _ in stream.queue.async { stream.stop() } }
            stream.queue.async { stream.start() }
        }
    }

    private func start() {
        guard !stopped else { return }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let stage = response.accepted ? "complete JPEG frame" : "HTTP response"
            output.finish(throwing: StreamFailure("Timed out waiting for a \(stage) on port 9100"))
        }
        timer.schedule(deadline: .now() + 6)
        timer.resume()
        timeout = timer
        connection.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                let request = "GET / HTTP/1.0\r\nHost: 127.0.0.1:9100\r\nConnection: close\r\n\r\n"
                connection.send(content: Data(request.utf8), completion: .contentProcessed { [weak self] error in
                    if let error { self?.output.finish(throwing: error) }
                    else { self?.read() }
                })
            case .failed(let error), .waiting(let error):
                output.finish(throwing: error)
            default: break
            }
        }
        connection.start(queue: queue)
    }

    private func read() {
        guard !stopped else { return }
        connection.receive(minimumIncompleteLength: 1, maximumLength: 256 * 1024) {
            [weak self] data, _, complete, error in
            guard let self, !stopped else { return }
            do {
                if let data {
                    let now = ProcessInfo.processInfo.systemUptime
                    for frame in try response.receive(data, at: now) {
                        timeout?.schedule(deadline: .now() + 6)
                        output.yield(window.append(frame))
                    }
                }
                if let error { throw error }
                if complete { throw StreamFailure("Port 9100 closed the stream") }
                read()
            } catch { output.finish(throwing: error) }
        }
    }

    private func stop() {
        stopped = true
        timeout?.cancel()
        connection.cancel()
    }
}
