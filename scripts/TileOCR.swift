import Foundation
import Vision

// One cropped PNG per line. Keep Vision loaded across discoveries.
func recognize(_ line: String) throws -> String {
    guard let data = Data(base64Encoded: line) else { return "-" }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US"]
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    guard let results = request.results, results.count == 1,
          let candidate = results[0].topCandidates(1).first,
          candidate.confidence >= 0.7,
          candidate.string.allSatisfy({ $0.isNumber }) else { return "-" }
    return candidate.string
}

while let line = readLine() {
    autoreleasepool {
        do { print(try recognize(line)) }
        catch { print("error") }
        fflush(stdout)
    }
}
