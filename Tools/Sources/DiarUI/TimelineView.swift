// Canvas-based timeline showing speaker segments as colored bars with a playhead.
// Scrollable when there are many speakers.

import SwiftUI

struct TimelineView: View {
    let segments: [DisplaySegment]
    let duration: Double
    let currentTime: Double
    let onSeek: (Double) -> Void

    private let labelWidth: CGFloat = 100
    private let rowHeight: CGFloat = 24
    private let rowPadding: CGFloat = 2
    private let maxVisibleHeight: CGFloat = 180

    private let speakerColors: [Color] = [
        .blue, .green, .orange, .purple, .red, .cyan, .pink, .yellow, .mint, .indigo,
    ]

    private var speakerKeys: [String] {
        var seen = Set<String>()
        var keys = [String]()
        for seg in segments {
            let key = seg.effectiveSpeaker
            if seen.insert(key).inserted {
                keys.append(key)
            }
        }
        return keys
    }

    private var contentHeight: CGFloat {
        max(CGFloat(speakerKeys.count) * (rowHeight + rowPadding) + 20, 60)
    }

    var body: some View {
        let needsScroll = contentHeight > maxVisibleHeight

        Group {
            if needsScroll {
                ScrollView(.vertical, showsIndicators: true) {
                    timelineCanvas
                }
                .frame(height: maxVisibleHeight)
            } else {
                timelineCanvas
            }
        }
        .background(Color.black.opacity(0.3))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private var timelineCanvas: some View {
        GeometryReader { geo in
            let timelineWidth = geo.size.width - labelWidth

            Canvas { context, size in
                guard duration > 0, timelineWidth > 0 else { return }

                let keyToRow = Dictionary(
                    uniqueKeysWithValues: speakerKeys.enumerated().map { ($1, $0) }
                )

                // Draw segment rectangles — opacity varies by identification
                for seg in segments {
                    guard let row = keyToRow[seg.effectiveSpeaker] else { continue }
                    let x = labelWidth + CGFloat(seg.start / duration) * timelineWidth
                    let w = CGFloat((seg.end - seg.start) / duration) * timelineWidth
                    let y = CGFloat(row) * (rowHeight + rowPadding)
                    let rect = CGRect(x: x, y: y, width: max(w, 1), height: rowHeight)
                    let color = speakerColors[seg.colorIndex % speakerColors.count]

                    let opacity: Double = switch seg.identificationKind {
                    case .unknown: 0.4
                    case .autoMatched: 0.7
                    case .pinned: 0.85
                    }
                    context.fill(
                        Path(roundedRect: rect, cornerRadius: 3),
                        with: .color(color.opacity(opacity))
                    )
                    // White top-edge accent for pinned segments
                    if seg.identificationKind == .pinned {
                        let accent = CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: 2)
                        context.fill(Path(accent), with: .color(.white.opacity(0.8)))
                    }
                }

                // Draw speaker labels
                for (idx, key) in speakerKeys.enumerated() {
                    let y = CGFloat(idx) * (rowHeight + rowPadding)
                    let displayName = segments.first(where: { $0.effectiveSpeaker == key })?.displayName ?? key
                    let text = Text(displayName).font(.caption).foregroundColor(.secondary)
                    context.draw(
                        context.resolve(text),
                        at: CGPoint(x: labelWidth - 8, y: y + rowHeight / 2),
                        anchor: .trailing
                    )
                }

                // Draw playhead
                let playheadX = labelWidth + CGFloat(currentTime / duration) * timelineWidth
                var playheadPath = Path()
                playheadPath.move(to: CGPoint(x: playheadX, y: 0))
                playheadPath.addLine(to: CGPoint(x: playheadX, y: contentHeight))
                context.stroke(playheadPath, with: .color(.white), lineWidth: 1.5)

                // Draw time axis
                let axisY = contentHeight - 16
                let tickCount = max(Int(duration / 30), 4)
                for i in 0...tickCount {
                    let t = duration * Double(i) / Double(tickCount)
                    let x = labelWidth + CGFloat(t / duration) * timelineWidth
                    let minutes = Int(t) / 60
                    let seconds = Int(t) % 60
                    let label = Text(String(format: "%d:%02d", minutes, seconds))
                        .font(.system(size: 9)).foregroundColor(.secondary)
                    context.draw(context.resolve(label), at: CGPoint(x: x, y: axisY), anchor: .top)
                }
            }
            .frame(height: contentHeight)
            .contentShape(Rectangle())
            .onTapGesture { location in
                guard duration > 0, timelineWidth > 0 else { return }
                let fraction = (location.x - labelWidth) / timelineWidth
                let time = Double(fraction) * duration
                onSeek(max(0, min(time, duration)))
            }
        }
        .frame(height: contentHeight)
    }
}
