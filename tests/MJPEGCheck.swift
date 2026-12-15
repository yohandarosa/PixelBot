import Foundation
import AppKit

@main
struct MJPEGCheck {
    static func main() async throws {
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 16, pixelsHigh: 9,
                                     bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false,
                                     isPlanar: false, colorSpaceName: .deviceRGB,
                                     bytesPerRow: 0, bitsPerPixel: 0)!
        let jpeg = bitmap.representation(using: .jpeg, properties: [:])!
        let header = "--BoundaryString\r\nContent-type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n\r\n"
        let packet = Data(header.utf8) + jpeg + Data("\r\n\r\n".utf8)
        let http = Data("HTTP/1.0 200 OK\r\nServer: WDA\r\nContent-Type: multipart/x-mixed-replace; boundary=--BoundaryString\r\n\r\n".utf8)
        var response = WDAResponse()
        var parts = try response.receive(http.prefix(15), at: 0)
        parts += try response.receive(http.dropFirst(15) + packet + packet, at: 1)
        precondition(parts.count == 2 && parts[0].jpeg == jpeg)
        for status in ["HTTP/1.1 404 Not Found", "HTTP/1.0 200 OK"] {
            var invalid = WDAResponse()
            do {
                _ = try invalid.receive(Data("\(status)\r\nContent-Type: text/html\r\n\r\n".utf8), at: 1)
                preconditionFailure("Accepted non-stream response")
            } catch let failure as StreamFailure {
                precondition(failure.localizedDescription.contains(status))
            }
        }
        var parser = MJPEGParser()
        var received: [CameraFrame] = []
        for byte in packet + packet {
            received += try parser.receive(Data([byte]), at: 1)
        }
        precondition(received.count == 2 && received[0].jpeg == jpeg)
        precondition(received[1].decode()?.width == 16)
        let batch = try parser.receive(packet + packet, at: 2)
        precondition(batch.count == 2)
        for invalid in ["--x\r\nContent-Length: 9000000\r\n\r\n", "--x\r\nContent-Length: 4\r\n\r\nxxxx"] {
            var broken = MJPEGParser()
            do {
                _ = try broken.receive(Data(invalid.utf8), at: 1)
                preconditionFailure("Accepted malformed frame")
            } catch is URLError {}
        }
        var window = FrameWindow(started: 0)
        for i in 0...50 {
            let frame = CameraFrame(jpeg: jpeg, received: 1 + Double(i) / 10, assemblyMS: 0)
            let sample = window.append(frame)
            if i > 0 { precondition(abs(sample.fps - 10) < 0.001) }
            precondition(sample.firstFrameMS == 1000)
            precondition(sample.frame.received == frame.received)
        }
        precondition(window.arrivals.count == 21)
        let distribution = Distribution((1...100).reversed().map(Double.init))
        precondition(distribution.p95 == 95 && distribution.maximum == 100)
        let stream = MJPEGStream.Samples(bufferingPolicy: .bufferingNewest(1)) { output in
            var latest = FrameWindow(started: 0)
            for i in 1...4 {
                output.yield(latest.append(CameraFrame(jpeg: jpeg, received: Double(i), assemblyMS: 0)))
            }
            output.finish()
        }
        var counts: [Int] = []
        for try await sample in stream { counts.append(sample.count) }
        precondition(counts == [4])
        print("Verified JPEG decoding, fragmentation, batching, invalid frames and 10 FPS window.")
    }
}
