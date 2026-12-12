/** Read-only, complete historical recall with explicit coverage and failures. */
import { createHash } from 'node:crypto'
import { lstatSync, readFileSync, readdirSync, realpathSync } from 'node:fs'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'
import { readEvent } from './events.mjs'

const EVENT_NAME = /^([A-Za-z0-9_-]{1,128})\.json$/
const DATE_RE = /(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}))?/
const dateOf = text => { const m = DATE_RE.exec(text); return m ? m[1] + (m[2] ? `T${m[2]}` : '') : null }

/** Windows are raw Unicode codepoints; end is exclusive and line is one-based. */
export function chunkText(text, { size = 800, overlap = 100 } = {}) {
  if (!Number.isInteger(size) || size < 1 || !Number.isInteger(overlap) || overlap < 0 || overlap >= size) {
    throw new RangeError('chunk size must be positive and overlap must be between 0 and size - 1')
  }
  const chars = Array.from(String(text ?? ''))
  const chunks = []
  let line = 1
  let cursor = 0
  for (let start = 0; start < chars.length; start += size - overlap) {
    while (cursor < start) { if (chars[cursor] === '\n') line += 1; cursor += 1 }
    const end = Math.min(chars.length, start + size)
    chunks.push({ text: chars.slice(start, end).join(''), start, end, line })
    if (end === chars.length) break
  }
  return chunks
}

function issue(source, error) {
  return { source, code: error?.code || 'INVALID_HISTORY', message: `${source}: ${error?.message || error}` }
}
function unsafe(message) { return Object.assign(new Error(message), { code: 'UNSAFE_HISTORY_PATH' }) }
function within(root, path) {
  const rel = relative(root, path)
  return !isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${sep}`)
}
function guardedPath(root, file, directory = false) {
  if (!within(root, resolve(file))) throw unsafe('path escapes history home')
  const stat = lstatSync(file)
  if (stat.isSymbolicLink()) throw unsafe('symbolic links are not allowed')
  if (directory ? !stat.isDirectory() : !stat.isFile()) throw unsafe(directory ? 'expected a directory' : 'expected a regular file')
  if (!within(realpathSync(root), realpathSync(file))) throw unsafe('resolved path escapes history home')
  return stat
}

/** A single safe snapshot also provides the content-based reload fingerprint. */
function snapshot(home) {
  const root = resolve(home)
  const errors = []
  const hash = createHash('sha256')
  const add = (...parts) => hash.update(JSON.stringify(parts)).update('\n')
  const result = { stream: null, entries: [], errors, fingerprint: '' }
  const fail = (source, error) => { const item = issue(source, error); errors.push(item); add('error', item.source, item.code, item.message) }
  try {
    const st = lstatSync(root)
    if (st.isSymbolicLink() || !st.isDirectory()) throw unsafe('history home must be a directory, not a symbolic link')
  } catch (error) {
    fail('history', error)
    result.fingerprint = hash.digest('hex')
    return result
  }
  try {
    const path = join(root, 'stream.md')
    guardedPath(root, path)
    const raw = readFileSync(path)
    add('stream.md', raw.toString('base64'))
    result.stream = new TextDecoder('utf-8', { fatal: true }).decode(raw).replace(/^\uFEFF/, '')
  } catch (error) { fail('stream', error) }
  const dir = join(root, 'events-v1')
  try {
    guardedPath(root, dir, true)
    for (const name of readdirSync(dir).sort()) {
      const source = `events-v1/${name}`
      // The outbox is publication bookkeeping, not an event archive.
      if (name === 'outbox') { add(source, 'outbox'); continue }
      const entry = { name, source, id: EVENT_NAME.exec(name)?.[1], event: null, error: null }
      try {
        const path = join(dir, name)
        guardedPath(root, path)
        const raw = readFileSync(path)
        add(source, raw.toString('base64'))
        // Temporary/auxiliary files affect invalidation but are not event records.
        if (!name.endsWith('.json')) continue
        if (!entry.id) throw new Error('invalid event filename')
        new TextDecoder('utf-8', { fatal: true }).decode(raw)
        // Keep the archive's established schema validation authoritative.
        entry.event = readEvent(root, entry.id)
        if (!entry.event) throw new Error('event disappeared while reading')
        guardedPath(root, path)
      } catch (error) {
        entry.error = issue(source, error)
        errors.push(entry.error)
        add('error', source, entry.error.code, entry.error.message)
      }
      if (name.endsWith('.json') || entry.error) result.entries.push(entry)
    }
  } catch (error) {
    if (error?.code === 'ENOENT') add('events-v1', 'missing')
    else fail('events-v1', error)
  }
  result.fingerprint = hash.digest('hex')
  return result
}

/** Only stream and event content participate; metadata timestamps are irrelevant. */
export function historyFingerprint(home) { return snapshot(home).fingerprint }

/**
 * Complete events replace their navigation summaries. Missing/corrupt archives
 * retain stream evidence, so an archive failure cannot erase existing history.
 */
export function loadHistory(home, { strict = false } = {}) {
  const snap = snapshot(home)
  const docs = []
  const coverage = {
    stream: { total: 0, indexed: 0, chunks: 0, represented: 0, references: [] },
    events: { total: snap.entries.length, complete: 0, pending: 0, interrupted: 0, invalid: 0, chunks: 0 },
    eventChunks: 0,
    representedStreamReferences: [],
  }
  const events = new Map()
  for (const entry of snap.entries) {
    if (entry.error || !entry.event) { coverage.events.invalid += 1; continue }
    const event = entry.event
    events.set(event.id, event)
    coverage.events[event.status] += 1
    if (event.status !== 'complete') continue
    for (const role of ['user', 'assistant']) {
      for (const chunk of chunkText(event[role])) {
        docs.push({
          ...chunk, id: `event:${event.id}:${role}:${chunk.start}:${chunk.end}`,
          source: `event/${event.id}`, file: entry.source, scope: 'event', date: event.started_at,
          event_id: event.id, role, event_status: event.status, source_label: `${role}_reported`,
        })
        coverage.events.chunks += 1
      }
    }
  }
  if (snap.stream !== null) {
    const lines = snap.stream.split(/\r?\n/)
    for (let index = 0; index < lines.length; index += 1) {
      const text = lines[index]
      if (!text.trim()) continue
      coverage.stream.total += 1
      const id = /\s+\[event=([A-Za-z0-9_-]{1,128})\]\s*$/.exec(text)?.[1]
      const event = id ? events.get(id) : null
      if (event?.status === 'complete') {
        const ref = { line: index + 1, event_id: id }
        coverage.representedStreamReferences.push(ref)
        coverage.stream.references.push(ref)
        coverage.stream.represented += 1
        continue
      }
      coverage.stream.indexed += 1
      for (const chunk of chunkText(text)) {
        const doc = { ...chunk, id: `stream:${index + 1}:${chunk.start}:${chunk.end}`, source: 'stream', file: 'stream.md', scope: 'stream', line: index + 1, date: dateOf(text) }
        if (id) Object.assign(doc, { event_id: id, event_status: event?.status || 'unverified', source_label: 'historical_unverified' })
        docs.push(doc)
        coverage.stream.chunks += 1
      }
    }
  }
  coverage.eventChunks = coverage.events.chunks
  const result = { docs, coverage, errors: snap.errors, fingerprint: snap.fingerprint }
  if (strict && snap.errors.length) {
    const error = new AggregateError(snap.errors.map(item => Object.assign(new Error(item.message), item)), 'history loading failed')
    error.history = result
    throw error
  }
  return result
}
