import Foundation

struct Distribution: Encodable {
    let median: Double
    let p95: Double
    let maximum: Double

    init(_ values: [Double]) {
        let sorted = values.sorted()
        median = (sorted[(sorted.count - 1) / 2] + sorted[sorted.count / 2]) / 2
        p95 = sorted[Int(ceil(Double(sorted.count) * 0.95)) - 1]
        maximum = sorted[sorted.count - 1]
    }
}

struct StreamReport: Encodable {
    let width, height, received, decoded: Int
    let seconds, receivedFPS, firstFrameMS: Double
    let arrivalGapMS, assemblyMS, decodeMS, receiptToDecodedMS: Distribution
}
