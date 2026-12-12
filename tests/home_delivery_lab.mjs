// Synthetic only. Real host room selection, preview, send validation and encrypted
// in-memory chat storage. Only encrypted demo settings go in the test directory.
import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';
import {DatabaseSync} from 'node:sqlite';
import {createInterface} from 'node:readline';
import {homeDelivery} from '../scripts/home_delivery.mjs';

const [context, query, count, temp, mode] = process.argv.slice(2);
const {MAX_BYTES, ROOM_MODELS} = await import(context);
const {vault} = await import(new URL('./vault.mjs', context));
const {conversation, payload} = await import(new URL('./turn.mjs', context));
const inbox = createInterface({input:process.stdin, crlfDelay:Infinity});
const replies = inbox[Symbol.asyncIterator]();
async function exchange(message) {
  console.log(JSON.stringify(message));
  return JSON.parse((await replies.next()).value);
}
const content = r => JSON.parse((r.input ?? r.messages).at(-1).content);

async function exercise(model) {
  const db = new DatabaseSync(':memory:');
  try {
    const book = vault(db, randomBytes(32), true, temp + model);
    const rooms = ['demo','other'].map(id => ({id, turns:[], at:1, brain:model}));
    book.save({...book.load(), active:'demo', rooms});
    const state = {book, login:()=>({}), budget:()=>30, reserve:()=>true};
    let approved, calls = 0, session = 'paired-demo';
    const host = conversation({state, mode:'demo', instructions:'Offline example', roomLab:async request => {
      // The host must have reconstructed exactly the approved base. Hand only
      // the prechecked augmented copy to the offline stand-in.
      assert.deepEqual(request, approved.base);
      assert.equal(request.model, model);
      assert.equal(approved.outgoing.model, request.model);
      assert.deepEqual(content(approved.outgoing).echo_evidence, approved.quotes);
      calls++;
      return {text:'收到。', model:request.model};
    }});
    const receive = cmd => host.receive(cmd);
    let unwanted = 0;
    const forbidden = () => { unwanted++; return {delivered:true}; };
    function current() {
      const b = book.load();
      const room = b.rooms.find(r=>r.id===b.active);
      return {session, room:b.active, branch:'a', version:b.version, model:room.brain,
        turn:room.turns.length+1};
    }
    const make = (maxBytes=MAX_BYTES, pipe=exchange) => homeDelivery({current, exchange:pipe, maxBytes});
    const choose = async id => {
      const result = await receive({op:'select', version:book.load().version, id});
      assert(result.ok);
    };
    async function plan(text=query) {
      const view = await receive({op:'plain', version:book.load().version, query:text, recent:true});
      assert(view.ok);
      const base = payload(view);
      assert.equal(base.model, model);
      return {view, base, shaped:structuredClone(base)};
    }
    // Route both request formats through the real local pipe. An attached
    // summary and a quotation must never become a fresh recall request.
    async function inspectHistory(text, attach) {
      const {view, shaped} = await plan(text);
      if (attach) {
        const last = (shaped.input ?? shaped.messages).at(-1);
        last.content = JSON.stringify({...content(shaped), earlier_conversation_summary:query,
          evidence:[{role:'user',text:query}]});
      }
      const turns = [];
      const check = make(MAX_BYTES, async message => {
        if ('text' in message) turns.push(message);
        return exchange(message);
      });
      const {evidence} = await check.preview(view, shaped);
      assert.deepEqual(turns, [{room:'demo', branch:'a', turn:current().turn, text}]);
      await check.cancel();
      return evidence;
    }
    for (const attach of [false, true]) {
      await exchange({reset:true});
      assert.equal((await inspectHistory(query, attach)).echo_evidence.length, Number(count));
      // The preview was cancelled. No focus should survive to the follow-up.
      for (const text of ['就那个呀', '好呀', '不要翻以前的记录。']) {
        assert.equal(await inspectHistory(text, attach), null);
      }
    }
    await exchange({reset:true});
    let bridge = make();
    let p = await plan();
    const preview = await bridge.preview(p.view, p.shaped);
    assert.equal(preview.evidence.echo_evidence.length, Number(count));
    assert.equal(calls, 0);
    await bridge.cancel();
    // A new tab may leave and come back to the same room. Version must still match.
    p = await plan();
    await bridge.preview(p.view, p.shaped);
    await choose('other');
    await choose('demo');
    await assert.rejects(bridge.send(p.view.revision, p.shaped, forbidden));
    assert.equal(calls, 0);
    for (const change of ['session','revision','request','model','disconnect','duringCheck']) {
      await exchange({reset:true});
      bridge = make(MAX_BYTES, async m => {
        if (m.recheck && change === 'disconnect') throw Error('closed');
        const result = await exchange(m);
        if (m.recheck && change === 'duringCheck') await choose('other');
        return result;
      });
      p = await plan();
      await bridge.preview(p.view, p.shaped);
      if (change === 'session') session += '-new';
      if (change === 'request') p.shaped.stream = true;
      const switchModel = brain => {
        const b = book.load();
        b.rooms.find(r=>r.id==='demo').brain = brain;
        book.save(b);
      };
      if (change === 'model') switchModel(ROOM_MODELS.find(m=>m!==model));
      await assert.rejects(bridge.send(p.view.revision + Number(change === 'revision'), p.shaped, forbidden));
      if (change === 'model') switchModel(model);
      if (change === 'duringCheck') await choose('demo');
    }
    assert.equal(calls, 0);
    await exchange({reset:true});
    p = await plan();
    const small = make(Buffer.byteLength(JSON.stringify(p.shaped)));
    assert.equal((await small.preview(p.view, p.shaped)).evidence, null);
    const skipped = await small.send(p.view.revision, p.shaped, async request => {
      assert.deepEqual(request, p.shaped);
      return {delivered:false};
    });
    assert.deepEqual(skipped, {delivered:false});
    bridge = make();
    for (const attempt of ['fail','ok','repeat','quiet']) {
      p = await plan(attempt === 'quiet' ? '嗯，晚安。' : query);
      const view = await bridge.preview(p.view, p.shaped);
      const expected = ['fail','ok'].includes(attempt);
      assert.equal(!!view.evidence, expected);
      const before = book.load();
      const result = await bridge.send(p.view.revision, p.shaped, async (request, selected) => {
        assert.deepEqual(selected, current());
        assert.equal(view.bytes, Buffer.byteLength(JSON.stringify(request)));
        assert(view.bytes <= MAX_BYTES);
        assert.equal(content(request).question, p.view.query);
        assert.deepEqual(content(request).evidence, content(p.shaped).evidence);
        if (expected) {
          assert.deepEqual(content(request).echo_evidence, view.evidence.echo_evidence);
          assert.equal(content(request).same_person_confirmed, false);
          assert.equal(content(request).same_event_confirmed, false);
          assert(!JSON.stringify(request).match(/record_id|receipt|content_sha256|conversation_id/));
        } else assert.deepEqual(request, p.shaped);
        if (attempt === 'fail') return {delivered:false};
        approved = {base:p.base, outgoing:request, quotes:view.evidence?.echo_evidence};
        const saved = await receive({op:'send', query:p.view.query, revision:p.view.revision, version:p.view.version});
        assert(saved.ok);
        return {delivered:true};
      });
      assert.equal(result.delivered, attempt !== 'fail');
      if (!result.delivered) assert.deepEqual(book.load(), before);
      if (attempt === 'ok' && mode === 'dialogue') {
        const resumed = await inspectHistory('就那个呀', true);
        assert.deepEqual(resumed.echo_evidence, view.evidence.echo_evidence);
      }
    }
    assert.equal(calls, 3);
    // Simulate a saved answer whose final acknowledgement was lost. Do not
    // infer failure from the transport error and send a second time.
    await exchange({reset:true});
    bridge = make(MAX_BYTES, async m => {
      if (m.delivered === true) throw Error('lost acknowledgement');
      return exchange(m);
    });
    p = await plan();
    const last = await bridge.preview(p.view, p.shaped);
    assert(last.evidence);
    const lost = await bridge.send(p.view.revision, p.shaped, async outgoing => {
      approved = {base:p.base, outgoing, quotes:last.evidence.echo_evidence};
      const saved = await receive({op:'send', query:p.view.query, revision:p.view.revision, version:p.view.version});
      return {delivered:saved.ok};
    });
    assert.deepEqual(lost, {delivered:true, reconcile:true});
    await assert.rejects(bridge.send(p.view.revision, p.shaped, forbidden));
    await exchange({reset:true});
    bridge = make();
    p = await plan();
    await bridge.preview(p.view, p.shaped);
    const unknown = await bridge.send(p.view.revision, p.shaped, () => { throw Error('timeout'); });
    assert.deepEqual(unknown, {delivered:null, reconcile:true});
    await assert.rejects(bridge.send(p.view.revision, p.shaped, forbidden));
    assert.equal(calls, 4);
    assert.equal(unwanted, 0);
    await choose('other');
    assert.deepEqual((await receive({op:'open'})).transcript, []);
    assert(!JSON.stringify(book.load()).includes('echo_evidence'));
    assert.equal(book.load().rooms.find(r=>r.id==='demo').turns.length, 4);
  } finally { db.close(); }
}

try {
  // The catalogue is the host's. Exercise every entry, including switching
  // away from it, without freezing the number of models on a particular day.
  assert(new Set(ROOM_MODELS).size >= 2);
  assert.equal(new Set(ROOM_MODELS).size, ROOM_MODELS.length);
  for (const model of ROOM_MODELS) await exercise(model);
} finally { inbox.close(); process.stdin.unref?.(); }
