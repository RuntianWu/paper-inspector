// pi-textfind: where text is printed inside raster images, read with macOS's own text recognition (Vision).
//
// The engine starts this helper once and keeps it running.  It reads one image path per line on stdin and answers
// each with one JSON line on stdout:
//     {"path": "...", "w": W, "h": H, "boxes": [[x, y, w, h, confidence, "text"], ...]}
// in image pixels with the origin at the top left, one box per word (Vision's lines split at spaces, so a long
// caption does not cover a whole tile).  An unreadable image answers {"path": "...", "error": "..."}.
// `pi-textfind --version` prints the protocol version and exits.
import CoreGraphics
import Foundation
import ImageIO
import Vision

let protocolVersion = "1"

func jsonString(_ s: String) -> String {
    var o = "\""
    for ch in s.unicodeScalars {
        switch ch {
        case "\"": o += "\\\""
        case "\\": o += "\\\\"
        case "\n", "\r", "\t": o += " "
        default:
            if ch.value < 0x20 { o += " " } else { o.unicodeScalars.append(ch) }
        }
    }
    return o + "\""
}

func answer(_ path: String) -> String {
    let head = "{\"path\": \(jsonString(path))"
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return head + ", \"error\": \"unreadable\"}"
    }
    let W = Double(img.width), H = Double(img.height)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false      // labels are units, gene names and numbers, not prose
    request.minimumTextHeight = 0
    do {
        try VNImageRequestHandler(cgImage: img, options: [:]).perform([request])
    } catch {
        return head + ", \"error\": \"recognition failed\"}"
    }
    var boxes: [String] = []
    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first else { continue }
        let line = candidate.string
        var start = line.startIndex
        while start < line.endIndex {
            while start < line.endIndex && line[start] == " " { start = line.index(after: start) }
            if start >= line.endIndex { break }
            var end = start
            while end < line.endIndex && line[end] != " " { end = line.index(after: end) }
            if let bb = try? candidate.boundingBox(for: start..<end)?.boundingBox {
                // Vision's boxes are normalised with the origin at the bottom left
                boxes.append(String(format: "[%.1f, %.1f, %.1f, %.1f, %.3f, %@]", bb.minX * W, (1 - bb.maxY) * H,
                                    bb.width * W, bb.height * H, Double(candidate.confidence),
                                    jsonString(String(line[start..<end]))))
            }
            start = end
        }
    }
    return head + ", \"w\": \(img.width), \"h\": \(img.height), \"boxes\": [" + boxes.joined(separator: ", ") + "]}"
}

if CommandLine.arguments.contains("--version") {
    print("pi-textfind \(protocolVersion)")
    exit(0)
}
setvbuf(stdout, nil, _IOLBF, 0)
while let line = readLine() {
    let path = line.trimmingCharacters(in: .whitespaces)
    if path.isEmpty { continue }
    autoreleasepool { print(answer(path)) }
    fflush(stdout)
}
