import { mkdtemp, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, expect, it, vi } from 'vitest'
import { CompactionId } from '@deepseek-ai/dsh-compaction'
import { Context } from '@deepseek-ai/cordis'
import { brandString } from '@deepseek-ai/dsh-brand'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop, { deriveRequestMessages } from '@deepseek-ai/dsh-agent-loop'
import { createDetachedSession } from '@deepseek-ai/dsh-agent-loop-testkit'
import LlmRuntime, { createUserMessage, type GenerateOptions } from '@deepseek-ai/dsh-llm'
import SessionStore from '@deepseek-ai/dsh-session-store'
import type { SessionId } from '@deepseek-ai/dsh-session'
import PersistedSessionDataService from '@deepseek-ai/dsh-session-data-persisted'
import * as Jsonl from '@deepseek-ai/dsh-session-persistence-jsonl'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import { defineContentToolFixture } from '@deepseek-ai/dsh-tool-testkit'
import { MockAdapter, textResponse, toolCallResponse } from './mock-adapter.ts'
import { HistoryKeywords } from '../src/history-keywords.ts'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'test-policy': { kind: 'test-policy'; form: 'instructions' }
  }
}

const contexts: Context[] = []
const roots: string[] = []
const options = { provider: 'mock', model: 'mock' }
const id = (name: string) => brandString<SessionId>(name)

afterEach(async () => {
  for (const ctx of contexts.splice(0)) await ctx.fiber.dispose()
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true })
})

async function boot(adapter: MockAdapter, historyCacheTokens = 8192, root?: string) {
  const ctx = new Context()
  contexts.push(ctx)
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(PersistedSessionDataService)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(NativeToolRegistry)
  await ctx.plugin(AgentRegistry)
  if (root) await ctx.plugin(Jsonl, { root, compression: 'none' })
  await ctx.plugin(AgentLoop, { historyCacheTokens })
  ctx.llm.registerAdapter(['mock'], adapter)
  return ctx
}

async function ask(agent: Agent, text: string) {
  agent.followup(createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }))
  await agent.whenIdle()
}

function visible(request: GenerateOptions) {
  return request.messages.flatMap(m => m.content.flatMap(b => b.type === 'text' ? [b.text] : [])).join('\n')
}

function result(request: GenerateOptions) {
  const msg = request.messages.at(-1)
  if (msg?.role !== 'tool' || msg.content[0]?.type !== 'text') throw new Error('Missing tool result')
  expect(msg.isError, msg.content[0].text).toBeFalsy()
  return msg.content[0].text
}

function ref(request: GenerateOptions, tag: string) {
  const match = visible(request).match(new RegExp('[0-9]+:[0-9]+:[0-9]+-' + tag, 'g'))?.at(-1)
  if (!match) throw new Error('No reference for ' + tag)
  return match
}

it('exposes typed refs, preserves static tools and replays the same model input from committed events', async () => {
  const adapter = new MockAdapter([textResponse('first answer'), textResponse('second answer')])
  const ctx = await boot(adapter)
  const agent = await ctx.agentLoop.create(id('replay'), options)
  await ask(agent, 'AZURE-739')
  await ask(agent, 'continue')
  expect(adapter.requests).toHaveLength(2)
  const [one, two] = adapter.requests
  expect(one!.tools?.map(t => t.name)).toEqual(expect.arrayContaining(['list_session_events', 'read_session_events', 'search_session_events']))
  expect(one!.tools).toEqual(two!.tools)
  expect(one!.messages.map(m => m.source?.kind)).toEqual(['system-prompt', 'user'])
  expect(visible(two!)).toContain('AZURE-739')
  expect(visible(two!)).toContain('first answer')
  expect(ref(two!, 'user')).toMatch(/^1:(\d+):\1-user$/)
  expect(two!.messages.filter(m => m.role === 'assistant')).toHaveLength(0)
  expect(two!.messages.map(m => m.source?.kind)).toMatchInlineSnapshot(`
    [
      "system-prompt",
      "session-history",
      "user",
    ]
  `)
  const events = await agent.session.readEvents()
  for (const [i, event] of events.filter(e => e.type === 'assistant/message').entries()) {
    const rebuilt = await createDetachedSession(ctx, { id: id('copy-' + i), seed: events.slice(0, event.seq) })
    expect(await deriveRequestMessages(rebuilt)).toEqual(adapter.requests[i]!.messages)
  }
})

it('retains the cached prefix and adds only the requested missing text on the next step', async () => {
  const adapter = new MockAdapter([
    textResponse('ok'), textResponse('ok'),
    toolCallResponse('read', 'read_session_events', { user_turns: [1], max_chars: 12 }),
    toolCallResponse('check', 'list_session_events', { turns: [1, 2, 3] }),
    textResponse('done'), textResponse('done'),
  ])
  const ctx = await boot(adapter, 240)
  const agent = await ctx.agentLoop.create(id('prefix'), options)
  await ask(agent, 'COLD_ID_7350' + 'x'.repeat(1024))
  await ask(agent, 'WARM_ID_8361')
  await ask(agent, 'compare both')
  await ask(agent, 'next')
  expect(adapter.requests).toHaveLength(6)
  expect(new Set(adapter.requests.map(r => JSON.stringify(r.tools))).size).toBe(1)
  const before = adapter.requests[2]!
  const after = adapter.requests[3]!
  expect(before.messages.map(m => m.source?.kind)).toEqual(['system-prompt', 'session-history', 'user'])
  expect(visible(before)).not.toMatch(/COLD_ID|through_seq|Recent readable refs|1:\d+:\d+-user/)
  expect(visible(before)).toContain('WARM_ID_8361')
  expect(after.messages.slice(0, before.messages.length).map(m => m.content)).toEqual(before.messages.map(m => m.content))
  expect(visible(after).match(/WARM_ID_8361/g)).toHaveLength(1)
  expect(visible(after).match(/COLD_ID_7350/g)).toHaveLength(1)
  expect(JSON.parse(result(after)).blocks[0]).toMatchObject({ turn: 1, content: 'COLD_ID_7350', next_offset: 12 })
  const status = JSON.parse(result(adapter.requests[4]!))
  expect(status).toMatchObject({ events: [], turn_count: 3, open_turn: 3, cache_budget_tokens: 240 })
  expect(status.cached_tokens).toBeGreaterThan(0)
  expect(status.cached_tokens).toBeLessThanOrEqual(240)
  expect(visible(adapter.requests[5]!)).not.toMatch(/COLD_ID|cached_tokens|turn_access/)
})

it('supports cold read, Unicode offsets, keyword intersections and a fixed list watermark', async () => {
  const adapter = new MockAdapter([
    textResponse('answer'),
    toolCallResponse('list', 'list_session_events', { turn: 1, limit: 2 }),
    request => {
      const page = JSON.parse(result(request))
      expect(page.events).toHaveLength(2)
      return toolCallResponse('next', 'list_session_events', { turn: 1, through_seq: page.through_seq, start_seq: page.next_start_seq })
    },
    request => {
      expect(result(request)).toContain('-user')
      return toolCallResponse('search', 'search_session_events', { query: '队列 RED' })
    },
    request => {
      const hits = JSON.parse(result(request)).hits
      expect(hits).toHaveLength(1)
      return toolCallResponse('read', 'read_session_events', { refs: [hits[0].ref], max_chars: 2 })
    },
    request => {
      const block = JSON.parse(result(request)).blocks[0]
      expect(block.content).toBe('🍐队')
      return toolCallResponse('more', 'read_session_events', { seqs: [block.seq], offset: block.next_offset })
    },
    textResponse('done'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('cold'), options)
  await ask(agent, '🍐队列 Red')
  await ask(agent, 'check history')
  expect(adapter.requests).toHaveLength(7)
  expect(adapter.requests[1]!.messages.map(m => m.source?.kind)).toEqual(['system-prompt', 'user'])
  expect(visible(adapter.requests[1]!)).not.toMatch(/Red|through_seq|\d+:\d+:\d+-user/)
  expect(JSON.parse(result(adapter.requests[2]!))).toMatchObject({ cached_tokens: 0, cache_budget_tokens: 0 })
  expect(JSON.parse(result(adapter.requests[3]!))).not.toHaveProperty('cached_tokens')
  expect(JSON.parse(result(adapter.requests[3]!))).not.toHaveProperty('cache_budget_tokens')
  expect(result(adapter.requests.at(-1)!)).toContain('列 Red')
  expect(adapter.requests.at(-1)!.messages.filter(m => m.role === 'tool')).toHaveLength(5)
})

it('skips open events in batches and publishes them only after the turn closes', async () => {
  let seq = 0
  let through = 0
  const adapter = new MockAdapter([
    textResponse('saved'),
    toolCallResponse('list', 'list_session_events', { turn: 2 }),
    request => {
      const page = JSON.parse(result(request))
      through = page.through_seq
      seq = page.events.find((row: { type: string }) => row.type === 'user/message').seq
      return toolCallResponse('mixed', 'read_session_events', { refs: [ref(request, 'user'), `2:${seq}:${seq}-user`] })
    },
    () => toolCallResponse('by-number', 'read_session_events', { seqs: [seq] }),
    toolCallResponse('by-turn', 'read_session_events', { turn: 2 }),
    request => toolCallResponse('mixed-seqs', 'read_session_events', { seqs: [seq, Number(ref(request, 'user').split(':')[1])] }),
    textResponse('done'),
    () => toolCallResponse('prefix', 'list_session_events', { seq, through_seq: through }),
    () => toolCallResponse('current', 'list_session_events', { seq }),
    request => toolCallResponse('read', 'read_session_events', { refs: [JSON.parse(result(request)).events[0].ref] }),
    textResponse('ok'),
  ])
  const ctx = await boot(adapter)
  const agent = await ctx.agentLoop.create(id('visibility'), options)
  await ask(agent, 'FIRST_PRIVATE')
  await ask(agent, 'CURRENT_TASK')
  await ask(agent, 'verify after closure')
  expect(adapter.requests).toHaveLength(11)
  const open = JSON.parse(result(adapter.requests[2]!))
  expect(open.turn_access).toMatchObject([{ turn: 2, access: 'unavailable', user_access: 'open' }])
  expect(open.open_turn).toBe(2)
  expect(open.events).toContainEqual(expect.objectContaining({ seq, access: 'hidden', details: {} }))
  expect(result(adapter.requests[2]!)).not.toContain('"ref":')
  expect(visible(adapter.requests[2]!)).toContain('CURRENT_TASK')
  for (const [request, index] of [[adapter.requests[3]!, 1], [adapter.requests[6]!, 0]] as const) {
    const text = result(request)
    expect(JSON.parse(text)).toMatchObject({
      blocks: [{ turn: 1, content: 'FIRST_PRIVATE' }],
      skipped: [{ index, turn: 2, reason: 'open' }],
    })
    expect(text).not.toContain('CURRENT_TASK')
    expect(text).not.toContain(`2:${seq}:${seq}-user`)
  }
  for (const request of adapter.requests.slice(4, 6)) {
    const failed = request.messages.at(-1)
    expect(failed).toMatchObject({ role: 'tool', isError: true })
    expect(JSON.stringify(failed)).toMatch(/current|open/i)
    expect(JSON.stringify(failed?.content)).toContain('2')
    expect(JSON.stringify(failed)).not.toMatch(/FIRST_PRIVATE|CURRENT_TASK/)
  }
  const failures = (await agent.session.readEvents()).filter(e => e.type === 'tool/result' && e.data.error)
  expect(failures).toHaveLength(2)
  for (const event of failures) {
    if (event.type === 'tool/result') expect(event.data.error).toMatchObject({ name: 'ToolArgsError', code: 'INVALID_ARGS' })
  }
  const prefix = JSON.parse(result(adapter.requests[8]!))
  expect(prefix).toMatchObject({ through_seq: through, open_turn: 2, events: [{ seq, access: 'hidden', details: {} }] })
  expect(prefix.events[0].ref).toBeFalsy()
  expect(prefix.turn_access).toEqual(open.turn_access)
  const current = JSON.parse(result(adapter.requests[9]!))
  expect(current.turn_access).toMatchObject([{ turn: 2, access: 'readable', user_access: 'readable' }])
  const listed = current.events[0]
  expect(listed).toMatchObject({ seq, access: 'text', ref: `2:${seq}:${seq}-user` })
  expect(JSON.parse(result(adapter.requests[10]!)).blocks[0].content).toBe('CURRENT_TASK')
})

it('seals tool metadata and results, excludes arguments and prevents recursive history reads', async () => {
  const adapter = new MockAdapter([
    toolCallResponse('call', 'echo', { text: 'SECRET_ARGUMENT' }), textResponse('finished'),
    toolCallResponse('list', 'list_session_events', { turn: 1 }),
    request => toolCallResponse('read', 'read_session_events', { refs: [ref(request, 'tooluse'), ref(request, 'toolresult')] }),
    textResponse('recalled'), toolCallResponse('again', 'read_session_events', { turn: 2 }), textResponse('done'),
  ])
  const ctx = await boot(adapter)
  ctx.tools.register(defineContentToolFixture({
    name: 'echo', description: 'read fixture', parameters: { text: { type: 'string' } },
    async execute() { return [{ type: 'text', text: 'PUBLIC_RESULT' }] },
  }))
  const agent = await ctx.agentLoop.create(id('tools'), options)
  await ask(agent, 'check')
  await ask(agent, 'recall')
  await ask(agent, 'again')
  expect(adapter.requests).toHaveLength(7)
  expect(visible(adapter.requests[2]!)).toContain('PUBLIC_RESULT')
  expect(JSON.stringify(adapter.requests[2]!.messages)).not.toContain('SECRET_ARGUMENT')
  const blocks = JSON.parse(result(adapter.requests[4]!)).blocks
  expect(blocks[0]).toMatchObject({ access: 'metadata', content: '', details: { tool_name: 'echo' } })
  expect(blocks[1].content).toBe('PUBLIC_RESULT')
  expect(result(adapter.requests[6]!)).not.toContain('PUBLIC_RESULT')
})

it('evicts complete turns and keeps an oversized entry available only via lookup', async () => {
  const adapter = new MockAdapter([
    textResponse('ok'), textResponse('ok'), textResponse('ok'),
    toolCallResponse('cold', 'read_session_events', { turn: 3, max_chars: 4 }), textResponse('done'),
  ])
  const ctx = await boot(adapter, 175)
  const agent = await ctx.agentLoop.create(id('fifo'), options)
  await ask(agent, 'OLD-' + 'x'.repeat(100))
  await ask(agent, 'NEXT-' + 'x'.repeat(100))
  await ask(agent, 'LONG-' + 'x'.repeat(1000))
  await ask(agent, 'read')
  expect(visible(adapter.requests[1]!)).toContain('OLD-')
  expect(visible(adapter.requests[2]!)).not.toContain('OLD-')
  expect(visible(adapter.requests[2]!)).toContain('NEXT-')
  expect(visible(adapter.requests[3]!)).not.toMatch(/NEXT-|LONG-/)
  expect(JSON.parse(result(adapter.requests[4]!)).blocks[0].content).toBe('LONG')
})

it('rejects a forged ref and does not cross session boundaries after disk resume', async () => {
  const root = await mkdtemp(join(tmpdir(), 'history-'))
  roots.push(root)
  const before = await boot(new MockAdapter([textResponse('saved')]), 8192, root)
  const first = await before.agentLoop.create(id('saved'), options)
  await ask(first, 'ORCHID-672')
  await before.fiber.dispose()
  const adapter = new MockAdapter([
    request => toolCallResponse('bad', 'read_session_events', { refs: [ref(request, 'user').replace('-user', '-assistant')] }),
    textResponse('done'), toolCallResponse('other', 'search_session_events', { query: 'ORCHID' }), textResponse('none'),
  ])
  const ctx = await boot(adapter, 8192, root)
  const resumed = await ctx.agents.resume({ resumeSessionId: id('saved'), agentOptions: options })
  await ask(resumed.agent, 'resume')
  expect(visible(adapter.requests[0]!)).toContain('ORCHID-672')
  expect(adapter.requests[1]!.messages.at(-1)).toMatchObject({ role: 'tool', isError: true })
  const other = await ctx.agentLoop.create(id('other'), options)
  await ask(other, 'look up')
  expect(visible(adapter.requests[2]!)).not.toContain('ORCHID-672')
  expect(JSON.parse(result(adapter.requests[3]!)).hits).toEqual([])
})

it('revokes shadowed text and routes the old turn to its summary even with no automatic history', async () => {
  const adapter = new MockAdapter([
    textResponse('old answer'), toolCallResponse('list', 'list_session_events', { turn: 1 }), textResponse('ok'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('replaced'), options)
  await ask(agent, 'WITHDRAWN')
  await ask(agent, 'before')
  const old = ref(adapter.requests[2]!, 'user')
  const seq = Number(old.split(':')[1])
  const through = agent.session.seq
  const nodes = agent.session.surface.nodes
  agent.session.append('user/message', createUserMessage({
    content: [{ type: 'text', text: 'APPROVED_SUMMARY' }], source: { kind: 'user' },
  }), {
    surfaceOp: { op: 'replace', startSeq: nodes[1]!, endSeq: nodes[2]! },
    sourceEventSeqs: [nodes[1]!, nodes[2]!],
  })
  const after = new MockAdapter([
    toolCallResponse('gone', 'read_session_events', { refs: [old] }),
    toolCallResponse('search', 'search_session_events', { query: 'WITHDRAWN' }),
    toolCallResponse('summary', 'read_session_events', { turn: 1 }),
    toolCallResponse('old-page', 'list_session_events', { seq, through_seq: through }),
    toolCallResponse('redirect', 'list_session_events', { seq }),
    request => toolCallResponse('follow', 'read_session_events', { refs: [JSON.parse(result(request)).summary_ref] }),
    toolCallResponse('original', 'read_session_events', { user_turns: [1] }),
    toolCallResponse('batch', 'read_session_events', { user_turns: [1, 2] }),
    toolCallResponse('preview', 'list_session_events', { turns: [1, 3], through_seq: through }),
    textResponse('done'),
  ])
  ctx.llm.registerAdapter(['after'], after)
  agent.model.select({ provider: 'after', model: 'mock' })
  await ask(agent, 'after')
  expect(after.requests).toHaveLength(10)
  expect(visible(after.requests[0]!)).not.toMatch(/summarized|\d+-summary|WITHDRAWN/)
  const summary = JSON.parse(result(after.requests[5]!)).summary_ref
  expect(summary).toMatch(/^0:\d+:\d+-summary$/)
  expect(after.requests[1]!.messages.at(-1)).toMatchObject({ role: 'tool', isError: true })
  const hint = JSON.stringify(after.requests[1]!.messages.at(-1))
  expect(hint).toContain('summary_ref')
  expect(hint).toContain(summary)
  expect(hint).not.toContain('WITHDRAWN')
  expect(JSON.parse(result(after.requests[2]!)).hits).toEqual([])
  expect(result(after.requests[3]!)).toContain('APPROVED_SUMMARY')
  expect(result(after.requests[3]!)).not.toContain('WITHDRAWN')
  expect(JSON.parse(result(after.requests[4]!)).summary_ref).toBeNull()
  for (const request of after.requests.slice(4, 6)) {
    const row = JSON.parse(result(request)).events[0]
    expect(row).toMatchObject({ seq, access: 'hidden', details: {} })
    expect(row.ref).toBeFalsy()
    expect(result(request)).not.toContain(old)
  }
  const directory = JSON.parse(result(after.requests[5]!))
  expect(directory.turn_access).toMatchObject([{ turn: 1, access: 'summary', user_access: 'summarized', summary_ref: summary }])
  expect(JSON.parse(result(after.requests[6]!)).blocks[0].content).toBe('APPROVED_SUMMARY')
  const skipped = [{ index: 0, turn: 1, reason: 'summarized', summary_ref: summary }]
  expect(JSON.parse(result(after.requests[7]!))).toMatchObject({ blocks: [], skipped })
  expect(JSON.parse(result(after.requests[8]!))).toMatchObject({ blocks: [{ turn: 2, content: 'before' }], skipped })
  for (const request of after.requests.slice(7)) expect(result(request)).not.toMatch(/WITHDRAWN|APPROVED_SUMMARY/)
  const preview = result(after.requests[9]!)
  expect(JSON.parse(preview).turn_access[1]).toMatchObject({ turn: 3, user_access: 'unknown_turn' })
  for (const text of [result(after.requests[4]!), preview]) {
    expect(text).not.toContain(summary)
    expect(text).not.toContain('summarized')
  }
})

it('distinguishes a hidden host message from the readable user message in the same closed turn', async () => {
  const adapter = new MockAdapter([
    textResponse('first'),
    toolCallResponse('list', 'list_session_events', { turn: 1 }),
    request => {
      const page = JSON.parse(result(request))
      const hidden = page.events.find((row: { type: string; access: string }) =>
        row.type === 'user/message' && row.access === 'hidden')
      return toolCallResponse('guess', 'read_session_events', { refs: [`1:${hidden.seq}:${hidden.seq}-user`] })
    },
    toolCallResponse('search', 'search_session_events', { query: 'FIND_ME' }),
    request => toolCallResponse('read', 'read_session_events', { refs: [JSON.parse(result(request)).hits[0].ref] }),
    textResponse('ok'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('host-rows'), options)
  agent.inject(createUserMessage({
    source: { kind: 'test-policy', form: 'instructions' },
    content: [{ type: 'text', text: 'HOST_ONLY' }],
  }))
  await ask(agent, 'FIND_ME')
  await ask(agent, 'look up the previous request')
  expect(adapter.requests).toHaveLength(6)
  const list = JSON.parse(result(adapter.requests[2]!))
  const users = list.events.filter((row: { type: string }) => row.type === 'user/message')
  expect(users).toHaveLength(2)
  expect(users[0]).toMatchObject({ access: 'hidden', details: {} })
  expect(users[0]).not.toHaveProperty('ref')
  const error = adapter.requests[3]!.messages.at(-1)
  expect(error).toMatchObject({ role: 'tool', isError: true })
  expect(JSON.stringify(error)).toContain('search_session_events')
  expect(JSON.stringify(error)).not.toContain('HOST_ONLY')
  expect(JSON.parse(result(adapter.requests[5]!)).blocks[0]).toMatchObject({
    access: 'text', ref: users[1].ref, content: 'FIND_ME',
  })
})

it('reads only the committed suffix, preserving host instructions outside the history budget', async () => {
  const adapter = new MockAdapter([textResponse('first'), textResponse('second'), textResponse('third')])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('suffix'), options)
  const read = vi.spyOn(agent.session, 'readEvents')
  agent.inject(createUserMessage({
    source: { kind: 'test-policy', form: 'instructions' },
    content: [{ type: 'text', text: 'KEEP_POLICY' }],
  }))
  for (const text of ['old task', 'another task', 'now']) await ask(agent, text)
  expect(read.mock.calls).toHaveLength(3)
  expect(read.mock.calls.map(call => call[0])).toEqual([0, read.mock.calls[0]![1], read.mock.calls[1]![1]])
  expect(visible(adapter.requests[2]!)).toContain('KEEP_POLICY')
  expect(visible(adapter.requests[2]!)).not.toContain('old task')
})

it('masks stale lookup results across a replacement and excludes quoted raw calls from a checkpoint', async () => {
  const adapter = new MockAdapter([
    textResponse('A'), toolCallResponse('lookup', 'read_session_events', { turn: 1 }),
    toolCallResponse('check', 'read_session_events', { turn: 1 }), textResponse('B'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('mask'), options)
  await ask(agent, 'WITHDRAWN_RESULT')
  const session = agent.session
  let request = 0
  ctx.on('agent/request', (_payload, next) => {
    if (++request === 2) {
      const [, start, end] = session.surface.nodes
      const compactionId = CompactionId('mask')
      const open = session.append('compaction/start', { compactionId, turn: 2 })
      const summary = session.append('compaction/summary', {
        compactionId, summary: [{ type: 'text', text: 'NEW_SUMMARY' }],
        shadowedRange: { start: start!, end: end! }, shadowedSeqs: [start!, end!],
        shadowedTokenCount: 12, provider: 'mock', model: 'mock',
      })
      session.append('user/message', createUserMessage({
        source: { kind: 'compact-checkpoint', compactionId },
        content: [{ type: 'text', text: 'NEW_SUMMARY\nQUOTED_PRIVATE_ARG' }],
      }), {
        surfaceOp: { op: 'replace', startSeq: start!, endSeq: end! },
        sourceEventSeqs: [open.seq, summary.seq, start!, end!],
      })
      session.append('compaction/end', { compactionId, turn: 2 })
    }
    return next()
  })
  await ask(agent, 'retrieve')
  expect(adapter.requests).toHaveLength(4)
  expect(result(adapter.requests[2]!)).toContain('Repeat the lookup')
  expect(result(adapter.requests[3]!)).toContain('NEW_SUMMARY')
  expect(visible(adapter.requests[3]!)).not.toMatch(/WITHDRAWN_RESULT|QUOTED_PRIVATE_ARG/)
})

it('keeps a checkpoint over an open turn even with automatic history disabled', async () => {
  const adapter = new MockAdapter([
    textResponse('answer'), toolCallResponse('list', 'list_session_events', { turn: 1 }),
    textResponse('resolved'), toolCallResponse('read', 'read_session_events', { turn: 2 }), textResponse('ok'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('open'), options)
  let request = 0
  ctx.on('agent/request', ({ agent }, next) => {
    if (++request === 3) {
      const sources = agent.session.surface.nodes.slice(1, 4)
      agent.session.append('user/message', createUserMessage({
        source: { kind: 'user' }, content: [{ type: 'text', text: 'LIVE_CHECKPOINT' }],
      }), {
        surfaceOp: { op: 'replace', startSeq: sources[0]!, endSeq: sources[2]! }, sourceEventSeqs: sources,
      })
    }
    return next()
  })
  await ask(agent, 'one')
  await ask(agent, 'two')
  await ask(agent, 'read')
  expect(adapter.requests).toHaveLength(5)
  expect(visible(adapter.requests[2]!)).toContain('LIVE_CHECKPOINT')
  expect(visible(adapter.requests[3]!)).not.toContain('LIVE_CHECKPOINT')
  expect(result(adapter.requests[4]!)).toContain('LIVE_CHECKPOINT')
})

it('retains large fallback candidates across keyword segment boundaries', () => {
  const index = new HistoryKeywords()
  for (let i = 1; i <= 257; i++) index.add(i, i === 1 || i === 257 ? '甲乙 Foo' : 'unrelated')
  index.add(258, 'x'.repeat(70_000) + '甲乙 FOO')
  expect([...index.candidates(['甲乙', 'foo'])]).toEqual([258, 257, 1])
})

it('skips a mismatched ref without guessing a replacement and supports a separate lookup by user turn', async () => {
  const adapter = new MockAdapter([
    textResponse('one'), textResponse('two'),
    request => {
      const first = ref(adapter.requests[1]!, 'user')
      const wrong = ref(request, 'assistant').replace('-assistant', '-user')
      return toolCallResponse('mismatch', 'read_session_events', { refs: [first, wrong], max_chars: 2048 })
    },
    toolCallResponse('retry', 'read_session_events', { user_turns: [1, 2], max_chars: 2048 }),
    toolCallResponse('reverse', 'read_session_events', { user_turns: [2, 1], max_chars: 1 }),
    toolCallResponse('continue', 'read_session_events', { user_turns: [2], offset: 1 }),
    textResponse('done'),
  ])
  const ctx = await boot(adapter)
  const agent = await ctx.agentLoop.create(id('user-turns'), options)
  agent.inject(createUserMessage({
    source: { kind: 'test-policy', form: 'instructions' },
    content: [{ type: 'text', text: 'HOST_ONLY' }],
  }))
  await ask(agent, 'FIRST_CODE')
  await ask(agent, '🍐SECOND_CODE')
  await ask(agent, 'read both')
  const mixed = result(adapter.requests[3]!)
  expect(JSON.parse(mixed)).toMatchObject({
    blocks: [{ turn: 1, content: 'FIRST_CODE' }],
    skipped: [{ index: 1, turn: 2, reason: 'reference_mismatch' }],
  })
  expect(mixed).not.toContain(ref(adapter.requests[2]!, 'assistant').replace('-assistant', '-user'))
  expect(mixed).not.toMatch(/SECOND_CODE|HOST_ONLY/)
  expect(JSON.parse(result(adapter.requests[4]!)).blocks).toMatchObject([
    { turn: 1, content: 'FIRST_CODE', ref: ref(adapter.requests[1]!, 'user') },
    { turn: 2, content: '🍐SECOND_CODE', ref: ref(adapter.requests[2]!, 'user') },
  ])
  expect(JSON.parse(result(adapter.requests[5]!)).blocks).toMatchObject([
    { turn: 2, content: '🍐', next_offset: 1 }, { turn: 1, content: 'F', next_offset: 1 },
  ])
  expect(JSON.parse(result(adapter.requests[6]!)).blocks[0]).toMatchObject({ content: 'SECOND_CODE', next_offset: null })
})

it('previews user access and reports every skipped turn in request order, even when none can be read', async () => {
  const turns = [3, 2, 4, 99, 1]
  const adapter = new MockAdapter([
    textResponse('one'), textResponse('two'), textResponse('three'),
    toolCallResponse('preview', 'list_session_events', { turns }),
    toolCallResponse('mixed', 'read_session_events', { user_turns: turns }),
    toolCallResponse('none', 'read_session_events', { user_turns: [2, 4, 99] }),
    textResponse('done'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('ambiguous'), options)
  await ask(agent, 'FIRST_CODE')
  agent.inject(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'OTHER_CODE' }] }))
  await ask(agent, 'SECOND_CODE')
  await ask(agent, 'THIRD_CODE')
  await ask(agent, 'OPEN_CODE')
  expect(visible(adapter.requests[3]!)).not.toMatch(/multiple_users|through_seq|4=open/)
  const preview = result(adapter.requests[4]!)
  expect(JSON.parse(preview)).toMatchObject({
    events: [],
    turn_access: [
      { turn: 3, access: 'readable', user_access: 'readable' },
      { turn: 2, access: 'readable', user_access: 'multiple_users' },
      { turn: 4, access: 'unavailable', user_access: 'open' },
      { turn: 99, access: 'unavailable', user_access: 'unknown_turn' },
      { turn: 1, access: 'readable', user_access: 'readable' },
    ],
  })
  expect(preview).not.toMatch(/_CODE|\d+:\d+:\d+-user/)
  const unavailable = [
    { turn: 2, reason: 'multiple_users' }, { turn: 4, reason: 'open' }, { turn: 99, reason: 'unknown_turn' },
  ]
  const mixed = result(adapter.requests[5]!)
  expect(JSON.parse(mixed)).toMatchObject({
    blocks: [{ turn: 3, content: 'THIRD_CODE' }, { turn: 1, content: 'FIRST_CODE' }],
    skipped: unavailable.map((item, i) => ({ ...item, index: i + 1 })),
  })
  expect(mixed).not.toMatch(/SECOND_CODE|OTHER_CODE|OPEN_CODE/)
  const none = result(adapter.requests[6]!)
  expect(JSON.parse(none)).toMatchObject({ blocks: [], skipped: unavailable.map((item, index) => ({ ...item, index })) })
  expect(none).not.toMatch(/_CODE/)
})

it('rejects malformed selectors before attempting a partial read', async () => {
  const invalid = [
    { user_turns: [1, 1] }, { user_turns: [0] }, { user_turns: [] },
    { user_turns: [1, 2, 3, 4, 5, 6, 7, 8, 9] }, { user_turns: [1, 2], offset: 1 },
    { user_turns: [1], cursor: '1:0' }, { user_turns: [1], turn: 1 },
    { user_turns: [1], seqs: [1] }, { user_turns: [1], refs: [] },
    { refs: ['DO_NOT_ECHO'] }, { refs: ['1:99999:99999-user'] },
  ]
  const adapter = new MockAdapter([
    textResponse('one'),
    toolCallResponse('empty', 'list_session_events', { turns: [] }),
    toolCallResponse('duplicate', 'list_session_events', { turns: [1, 1] }),
    toolCallResponse('conflict', 'list_session_events', { turns: [1], seq: 1 }),
    ...invalid.map((args, i) => toolCallResponse('bad-' + i, 'read_session_events', args)),
    textResponse('done'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('invalid'), options)
  await ask(agent, 'FIRST_CODE')
  await ask(agent, 'OPEN_CODE')
  const errors = adapter.requests.slice(2).map(request => request.messages.at(-1))
  expect(errors).toHaveLength(invalid.length + 3)
  for (const error of errors) {
    expect(error).toMatchObject({ role: 'tool', isError: true })
    expect(JSON.stringify(error)).not.toMatch(/_CODE|DO_NOT_ECHO/)
  }
  expect(JSON.stringify(errors.at(-1))).toContain('refs[0]')
})

it('reports old failures only on explicit lookup and keeps the same tools across failures', async () => {
  const fail = (): never => { throw new Error('synthetic failure') }
  const adapter = new MockAdapter([
    fail, fail, ...Array.from({ length: 26 }, () => textResponse('ok')),
    toolCallResponse('mixed', 'read_session_events', { user_turns: [1, 28, 2] }),
    textResponse('done'),
    ...Array.from({ length: 9 }, () => [fail, textResponse('ok')]).flat(),
    toolCallResponse('older', 'list_session_events', { turns: [1, 28] }),
    textResponse('done'),
  ])
  const ctx = await boot(adapter, 0)
  const agent = await ctx.agentLoop.create(id('old-failures'), options)
  for (let n = 1; n <= 28; n++) await ask(agent, 'sample-' + n)
  await ask(agent, 'read')
  expect(visible(adapter.requests[28]!)).not.toMatch(/=failed|through_seq/)
  expect(JSON.parse(result(adapter.requests[29]!))).toMatchObject({
    blocks: [{ turn: 28, content: 'sample-28' }],
    skipped: [{ index: 0, turn: 1, reason: 'failed' }, { index: 2, turn: 2, reason: 'failed' }],
  })
  for (let n = 0; n < 18; n++) await ask(agent, 'more')
  await ask(agent, 'verify')
  expect(new Set(adapter.requests.map(r => JSON.stringify(r.tools))).size).toBe(1)
  expect(adapter.requests.at(-2)!.messages.map(m => m.source?.kind)).toEqual(['system-prompt', 'user'])
  expect(JSON.parse(result(adapter.requests.at(-1)!)).turn_access).toMatchObject([
    { turn: 1, user_access: 'failed' }, { turn: 28, user_access: 'readable' },
  ])
})
