/** Bounded character and adjacent-pair postings for literal multilingual queries. */
const segmentSize = 128
const maxKeys = 2048
const maxLength = 65_536

function keys(text: string): Set<string> {
  const result = new Set<string>()
  let previous = ''
  for (const point of text.toLowerCase()) {
    result.add(point)
    if (previous) result.add(previous + point)
    if (result.size > maxKeys) break
    previous = point
  }
  return result
}

interface Segment {
  readonly seqs: number[]
  readonly postings: Map<string, bigint>
  fallback: bigint
}

/** Candidate selection only. The reader checks each match against projected text. */
export class HistoryKeywords {
  private readonly segments: Segment[] = []

  /** Index a newly visible event without truncating large inputs.
   * @param seq - public event number.
   * @param text - authorized plain text.
   */
  add(seq: number, text: string): void {
    let segment = this.segments.at(-1)
    if (!segment || segment.seqs.length === segmentSize) {
      segment = { seqs: [], postings: new Map(), fallback: 0n }
      this.segments.push(segment)
    }
    const bit = 1n << BigInt(segment.seqs.length)
    segment.seqs.push(seq)
    const features = text.length > maxLength ? undefined : keys(text)
    if (!features || features.size > maxKeys) {
      segment.fallback |= bit
      return
    }
    for (const key of features) segment.postings.set(key, (segment.postings.get(key) ?? 0n) | bit)
  }

  /** @param words - nonempty query terms.
   * @returns Candidate event numbers in reverse projection order.
   */
  *candidates(words: string[]): Generator<number> {
    const required = new Set(words.flatMap(word => [...keys(word)]))
    for (let i = this.segments.length - 1; i >= 0; i--) {
      const segment = this.segments[i]
      if (!segment) continue
      let bits = (1n << BigInt(segment.seqs.length)) - 1n
      for (const key of required) {
        bits &= segment.postings.get(key) ?? 0n
        if (!bits) break
      }
      bits |= segment.fallback
      for (let j = segment.seqs.length - 1; j >= 0 && bits; j--) {
        const seq = segment.seqs[j]
        if (seq !== undefined && (bits & (1n << BigInt(j)))) yield seq
      }
    }
  }
}
