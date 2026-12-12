/** Explicit human-reviewed candidates from complete archived turns. Never writes facts while mining. */
import { closeSync, existsSync, fsyncSync, lstatSync, linkSync, mkdirSync, openSync, readFileSync, readdirSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createHash, randomUUID } from 'node:crypto'
import { addFact, readCatalog, validateFact } from './catalog.mjs'
import { readEvent } from './events.mjs'

export const REVIEWS_FILE = 'reviews-v1.json'
const clean = value => typeof value === 'string' && value.trim() && !/[\u0000-\u001f\u007f]/u.test(value)
const same = (a, b) => canonical(a) === canonical(b)
function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value && typeof value === 'object') return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`
  return JSON.stringify(value)
}
const digest = value => createHash('sha256').update(canonical(value)).digest('hex')
const short = (value, max) => [...value].slice(0, max).join('')
const rules = [
  ['correction', /(?:纠正[：:]?|更正[：:]?|之前.{0,30}(?:说错|有误|不对)|应改为|不是.{1,60}而是|\b(?:correction|I was wrong|correcting|instead of)\b)/iu],
  ['plan', /(?:计划[：:]?|打算|准备(?:先|将|开始|进行|做)|下一步(?:将|要|是)|\b(?:plan to|planning to|will implement|will build|will test|next step is)\b)/iu],
  ['constraint', /(?:约束[：:]?|必须|不得|禁止|不允许|不要|只能|只允许|以后.{0,24}(?:都|一律|用|使用)|始终|\b(?:must(?: not)?|never|do not|always|required to|only allowed)\b)/iu],
  ['decision', /(?:决定[：:]?|确定(?:采用|使用|选)|选择(?:采用|使用|了)|默认(?:采用|使用)|改为使用|\b(?:we decided|I decided|I selected|we selected|decision:|use .{1,35} by default)\b)/iu],
  ['result', /(?:结果[：:]|测试(?:已|已经)?(?:通过|失败)|验证(?:已)?(?:成功|通过|失败)|已经完成|已完成|\b(?:tests? passed|tests? failed|successfully completed|result:|verified that|I (?:have )?completed)\b)/iu],
]

function mine(event) {
  const candidates = []
  for (const role of ['user', 'assistant']) {
    let fenced = false
    // Keep original substrings: evidence matching must never depend on rewritten text.
    for (const line of event[role].split(/\r?\n/u)) {
      if (/^\s*(?:```|~~~)/u.test(line)) { fenced = !fenced; continue }
      if (fenced) continue
      for (const part of line.match(/[^。！？!?]+[。！？!?]?/gu) || []) {
        const quote = short(part.trim(), 1200)
        if (!clean(quote)) continue
        const hit = rules.map(([kind, pattern]) => ({kind, match: pattern.exec(quote)})).find(row => row.match)
        if (!hit) continue
        const id = `c_${digest({event_id: event.id, role, quote}).slice(0, 40)}`
        candidates.push({ id, event_id: event.id, role, quote, kind: hit.kind, claim: short(quote, 600), observed_at: new Date(event.updated_at).toISOString(), state: 'pending', reason: role === 'assistant' ? `Explicit ${hit.kind} wording in an assistant report; not independently verified.` : `Explicit ${hit.kind} wording in a user message.`, cues: [hit.match[0]] })
      }
    }
  }
  return candidates
}
function regular(path, what) {
  const stat = lstatSync(path)
  if (!stat.isFile() || stat.isSymbolicLink()) throw new Error(`${what} must be a regular file, not a symbolic link`)
}
function readJournal(home) {
  const path = join(home, REVIEWS_FILE)
  if (!existsSync(path)) return {version: 1, reviews: []}
  regular(path, 'review journal')
  const journal = JSON.parse(readFileSync(path, 'utf8'))
  if (!journal || journal.version !== 1 || !Array.isArray(journal.reviews) || Object.keys(journal).sort().join(',') !== 'reviews,version') throw new Error('invalid review journal')
  const seen = new Set()
  for (const review of journal.reviews) {
    if (!review || !/^c_[a-f0-9]{40}$/u.test(review.candidate_id) || seen.has(review.candidate_id) || !['accepting', 'accepted', 'dismissed'].includes(review.state) || !clean(review.reviewed_at) || !Number.isFinite(Date.parse(review.reviewed_at)) || !review.source || !clean(review.source.quote) || [...review.source.quote].length > 1200 || !['user', 'assistant'].includes(review.source.role) || !/^[A-Za-z0-9_-]{1,128}$/u.test(review.source.event_id) || review.candidate_id !== `c_${digest(review.source).slice(0,40)}`) throw new Error('invalid review record')
    if (review.state === 'dismissed' && (!clean(review.reason) || [...review.reason].length > 1200)) throw new Error('dismissal requires a short reason')
    if (review.state !== 'dismissed') {
      validateFact(review.fact)
      if (!same(review.source, review.fact.source)) throw new Error('review fact source mismatch')
    }
    seen.add(review.candidate_id)
  }
  return journal
}
function atomicJournal(home, journal) {
  const path = join(home, REVIEWS_FILE), tmp = `${path}.tmp-${process.pid}-${randomUUID()}`
  if (existsSync(path)) regular(path, 'review journal')
  let fd
  try {
    fd = openSync(tmp, 'wx'); writeFileSync(fd, `${JSON.stringify(journal, null, 2)}\n`, 'utf8'); fsyncSync(fd); closeSync(fd); fd = undefined
    renameSync(tmp, path)
    // fsync the directory when supported (Windows does not support directory handles here).
    try { const dir = openSync(home, 'r'); try { fsyncSync(dir) } finally { closeSync(dir) } } catch {}
  } finally { if (fd !== undefined) closeSync(fd); try { unlinkSync(tmp) } catch (error) { if (error.code !== 'ENOENT') throw error } }
}
function sourceOf(candidate) { return {event_id: candidate.event_id, role: candidate.role, quote: candidate.quote} }

export function listCandidates(home, {query = '', includeReviewed = false} = {}) {
  const errors = [], found = new Map(), dir = join(home, 'events-v1')
  let journal
  try { journal = readJournal(home) } catch (error) { return {candidates: [], errors: [{file: REVIEWS_FILE, error: error.message}], counts: {total: 0, pending: 0, accepted: 0, dismissed: 0, shown: 0}} }
  if (existsSync(dir)) {
    if (lstatSync(dir).isSymbolicLink() || !lstatSync(dir).isDirectory()) errors.push({file: 'events-v1', error: 'event directory must be a regular directory, not a symbolic link'})
    else for (const name of readdirSync(dir).sort()) {
      if (!/^[A-Za-z0-9_-]{1,128}\.json$/u.test(name)) continue
      try {
        regular(join(dir, name), 'event archive')
        const event = readEvent(home, name.slice(0, -5))
        if (event?.status !== 'complete') continue
        for (const candidate of mine(event)) if (!found.has(candidate.id)) found.set(candidate.id, candidate)
      } catch (error) { errors.push({file: `events-v1/${name}`, error: error.message}) }
    }
  }
  const reviews = new Map(journal.reviews.map(review => [review.candidate_id, review]))
  // A committed fact is sufficient to recover an interrupted accepting journal entry.
  let catalog
  if (journal.reviews.some(review => review.state !== 'dismissed')) {
    try { catalog = readCatalog(home) } catch (error) { errors.push({file: 'catalog.json', error: error.message}) }
  }
  const all = [...found.values()].map(candidate => {
    const review = reviews.get(candidate.id)
    if (!review || !same(sourceOf(candidate), review.source)) return candidate
    if (review.state === 'dismissed') return {...candidate, state: 'dismissed', review_reason: review.reason}
    const committed = catalog?.facts.some(fact => same(fact, review.fact))
    if (committed) return {...candidate, state: 'accepted', fact_id: review.fact.id, ...(review.reason ? {review_reason: review.reason} : {})}
    if (review.state === 'accepted') errors.push({file: REVIEWS_FILE, error: `accepted fact missing or invalid for ${candidate.id}`})
    return candidate
  }).sort((a,b) => a.observed_at.localeCompare(b.observed_at) || a.id.localeCompare(b.id))
  const counts = {total: all.length, pending: 0, accepted: 0, dismissed: 0, shown: 0}
  for (const candidate of all) counts[candidate.state]++
  const needle = String(query).trim().toLocaleLowerCase()
  const candidates = all.filter(candidate => (includeReviewed || candidate.state === 'pending') && (!needle || [candidate.id, candidate.event_id, candidate.kind, candidate.quote, candidate.claim].some(value => value.toLocaleLowerCase().includes(needle))))
  counts.shown = candidates.length
  return {candidates, errors, counts}
}

function claimLock(path, owner) {
  // Publish a fully written owner record atomically; death cannot leave an empty lock.
  const tmp = `${path}.owner-${randomUUID()}`
  let fd
  try {
    fd = openSync(tmp, 'wx'); writeFileSync(fd, JSON.stringify(owner)); fsyncSync(fd); closeSync(fd); fd = undefined
    linkSync(tmp, path)
  } finally {
    if (fd !== undefined) closeSync(fd)
    try { unlinkSync(tmp) } catch (error) { if (error.code !== 'ENOENT') throw error }
  }
}
function lockOwner(path) {
  regular(path, 'review lock')
  const raw = readFileSync(path, 'utf8'), owner = JSON.parse(raw)
  if (!Number.isSafeInteger(owner.pid) || owner.pid < 1 || typeof owner.token !== 'string') throw new Error('invalid review lock; inspect it before removing')
  let alive = true
  try { process.kill(owner.pid, 0) } catch (error) { if (error.code === 'ESRCH') alive = false }
  return {raw, owner, alive}
}
function releaseLock(path, owner) {
  try { if (lockOwner(path).owner.token === owner.token) unlinkSync(path) } catch (error) { if (error.code !== 'ENOENT') throw error }
}
async function withReviewLock(home, action) {
  mkdirSync(home, {recursive: true})
  const path = join(home, '.reviews.lock'), owner = {pid: process.pid, token: randomUUID()}
  try { claimLock(path, owner) }
  catch (error) {
    if (error.code !== 'EEXIST') throw error
    const previous = lockOwner(path)
    if (previous.alive) throw new Error('reviews are being updated concurrently')
    // Recovery has its own owner record and is specific to this dead lock token.
    const recovery = `${path}.recovery-${digest(previous.owner).slice(0, 16)}`
    try { claimLock(recovery, owner) }
    catch (guardError) {
      if (guardError.code !== 'EEXIST') throw guardError
      const guard = lockOwner(recovery)
      if (guard.alive) throw new Error('review lock recovery is concurrent; retry')
      if (readFileSync(recovery, 'utf8') === guard.raw) unlinkSync(recovery)
      claimLock(recovery, owner)
    }
    try {
      if (existsSync(path) && readFileSync(path, 'utf8') === previous.raw) unlinkSync(path)
      claimLock(path, owner)
    } finally { releaseLock(recovery, owner) }
  }
  try { return await action() } finally { releaseLock(path, owner) }
}

export async function reviewCandidate(home, {candidate_id, decision, fact, reason} = {}) {
  if (!/^c_[a-f0-9]{40}$/u.test(candidate_id || '') || !['accept', 'dismiss'].includes(decision)) throw new Error('valid candidate_id and accept/dismiss decision required')
  if (reason !== undefined && (!clean(reason) || [...reason].length > 1200)) throw new Error('reason must be a short nonempty string without controls')
  if (decision === 'dismiss' && !reason) throw new Error('dismissal requires a reason')
  if (decision === 'accept') validateFact(fact)
  // Lock ordering is always reviews -> catalog; catalog code never acquires this lock.
  return withReviewLock(home, async () => {
    const journal = readJournal(home), listed = listCandidates(home, {includeReviewed: true})
    const candidate = listed.candidates.find(item => item.id === candidate_id)
    if (!candidate) throw new Error('candidate unavailable: source must be a valid complete archive with the original quote')
    const source = sourceOf(candidate), old = journal.reviews.find(review => review.candidate_id === candidate_id)
    if (decision === 'accept' && !same(fact.source, source)) throw new Error('fact source must exactly match the candidate')
    if (old?.state === 'dismissed') {
      if (decision !== 'dismiss' || old.reason !== reason) throw new Error('candidate already dismissed with a different review')
      return {candidate, review: old, idempotent: true}
    }
    if (old && decision === 'dismiss') throw new Error('candidate already has an acceptance review')
    if (old && !same(old.fact, fact)) throw new Error('candidate already has a different acceptance review')
    if (decision === 'dismiss') {
      const review = {candidate_id, state: 'dismissed', source, reason, reviewed_at: new Date().toISOString()}
      journal.reviews.push(review); atomicJournal(home, journal)
      return {candidate: {...candidate, state: 'dismissed', review_reason: reason}, review, idempotent: false}
    }
    const catalog = readCatalog(home), existing = catalog.facts.find(item => item.id === fact.id)
    if (existing && !same(existing, fact)) throw new Error('fact id already exists with different content')
    for (const id of fact.supersedes) {
      const prior = catalog.facts.find(item => item.id === id)
      if (!prior || prior.key !== fact.key) throw new Error(`invalid supersedes reference ${id}`)
    }
    if (old?.state === 'accepted' && !existing) throw new Error('accepted fact is missing; review journal requires repair')
    const review = old || {candidate_id, state: 'accepting', source, fact, ...(reason ? {reason} : {}), reviewed_at: new Date().toISOString()}
    if (!old) { journal.reviews.push(review); atomicJournal(home, journal) }
    if (!existing) await addFact(home, fact, {readEvent: (archiveHome, id) => {
      const event = readEvent(archiveHome, id)
      if (event?.status !== 'complete') throw new Error('candidate evidence must still be a complete event')
      return event
    }})
    review.state = 'accepted'; atomicJournal(home, journal)
    return {candidate: {...candidate, state: 'accepted', fact_id: fact.id}, review, fact, idempotent: Boolean(existing)}
  })
}
