/** The online and CLI recall view: all history + event passages + name-only cards/facts. */
import { loadCorpus } from './search.mjs'
import { loadHistory, historyFingerprint } from './history.mjs'
import { fingerprint } from './store.mjs'

export function recallFingerprint(home) {
  return `${fingerprint(home)}|${historyFingerprint(home)}`
}

export function loadRecallCorpus(home, options = {}) {
  const errors = []
  let navigation
  try {
    navigation = loadCorpus(home, { ...options, strict: true }).filter(doc => doc.source !== 'stream')
  } catch (error) {
    if (options.strict) throw error
    errors.push({ source: 'navigation', code: 'unavailable', message: error.message })
    navigation = loadCorpus(home, options).filter(doc => doc.source !== 'stream')
  }
  const history = loadHistory(home, options)
  const docs = [...history.docs, ...navigation]
  errors.push(...history.errors)
  return {
    docs, errors, degraded: errors.length > 0,
    coverage: { ...history.coverage, workspace: navigation.filter(d => d.source.startsWith('ws/')).length,
      facts: navigation.filter(d => d.source.startsWith('fact/')).length, documents: docs.length },
  }
}
