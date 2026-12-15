import Foundation

@main
struct StreamProbe {
    static var now: Double { ProcessInfo.processInfo.systemUptime }

    static func main() async {
        do {
            let report = try await measure()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
        } catch {
            FileHandle.standardError.write(Data("MJPEG failed: \(error.localizedDescription) Check WDA and iproxy 9100:9100.\n".utf8))
            exit(1)
        }
    }

    static func measure() async throws -> StreamReport {
        var first: StreamSample?
        var gaps = [Double](), assembly = [Double](), decode = [Double](), age = [Double]()
        var lastUpdate = -1
        for try await sample in MJPEGStream.connect() {
            if first == nil { first = sample }
            guard let first else { continue }
            let start = now
            guard let image = sample.frame.decode() else { throw URLError(.cannotDecodeContentData) }
            let ready = now
            decode.append((ready - start) * 1000)
            age.append((ready - sample.frame.received) * 1000)
            assembly.append(sample.frame.assemblyMS)
            if let gap = sample.intervalMS { gaps.append(gap) }
            let elapsed = sample.frame.received - first.frame.received
            if Int(elapsed) != lastUpdate {
                lastUpdate = Int(elapsed)
                let line = String(format: "%2ds  %5.1f FPS  %dx%d  %.1f ms decode\n",
                                  lastUpdate, sample.fps, image.width, image.height, decode.last ?? 0)
                FileHandle.standardError.write(Data(line.utf8))
            }
            if elapsed >= 15 {
                return StreamReport(width: image.width, height: image.height, received: sample.count,
                                    decoded: decode.count, seconds: elapsed,
                                    receivedFPS: Double(sample.count - first.count) / elapsed,
                                    firstFrameMS: sample.firstFrameMS, arrivalGapMS: Distribution(gaps),
                                    assemblyMS: Distribution(assembly), decodeMS: Distribution(decode),
                                    receiptToDecodedMS: Distribution(age))
            }
        }
        throw URLError(.networkConnectionLost)
    }
}
