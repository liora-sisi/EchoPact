"""Opt-in, offline integration rehearsal with a trusted local 归家 context module.

Set ECHO_HOME_CONTEXT_MODULE and run pytest tests/active_home_lab.py explicitly.
Uses synthetic records only, never the handset service or a provider.
"""
import json
import os
import subprocess
from pathlib import Path
from threading import Timer

from test_active_dialogue import pair, pilot, MENTION
from test_story_trail import line, setup_archive, story_scope
from backend.mcp.delivery import DeliveryScope
from backend.mcp.everyday_recall import EverydayRecall
from scripts.everyday_recall import host_lines


def _context_files(module, *, with_turn=False):
    # Keep the offline rehearsal file-scoped even when the host adds helpers.
    # In particular, never grant reads of the entire host or its data folder.
    helpers = ["life.mjs", "dates.mjs"]
    if with_turn:
        helpers.extend(["turn.mjs", "vault.mjs", "archive.mjs", "keepsakes.mjs"])
    return (module, *(module.with_name(name) for name in helpers))


def test_host_preview_and_save(pair, tmp_path):
    scope = DeliveryScope.bind(pair[0], room="demo", branch="a",
                               sources=[("chatgpt-official-export-v1", "fiction-room", "fiction-branch")])
    _host(EverydayRecall(pair[0], delivery=scope), MENTION, tmp_path)


def test_host_three_origins_and_save(tmp_path):
    gateway = setup_archive(tmp_path, [
        line("A", 1, "周五去取海风画册。"),
        line("B", 2, "因为书店盘点，海风画册改到周六取。"),
        line("C", 3, "海风画册已经拿回来了。"),
    ])
    _host(EverydayRecall(gateway, story_turns=True, delivery=story_scope(gateway, "demo", "a")),
          "海风画册后来怎么样了？", tmp_path)


def _host(reader, question, tmp_path):
    """Private duplex pipe. Only the checked-in synthetic trials can enter this driver."""
    module = Path(os.environ["ECHO_HOME_CONTEXT_MODULE"]).resolve(strict=True)
    lab = Path(__file__).with_name("home_delivery_lab.mjs").resolve()
    bridge = lab.parents[1] / "scripts" / "home_delivery.mjs"
    files = [lab, bridge, *_context_files(module, with_turn=True), tmp_path]
    cmd = ["node", "--permission", *("--allow-fs-read=" + str(p) for p in files),
           "--allow-fs-write=" + str(tmp_path), str(lab), module.as_uri(), question, "3", str(tmp_path / "lab-"),
           "story" if reader.story_turns else "dialogue"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", cwd=tmp_path) as proc:
        timeout = Timer(30, proc.kill)
        timeout.start()
        try:
            for reply in host_lines(reader, proc.stdout):
                proc.stdin.write(json.dumps(reply) + "\n")
                proc.stdin.flush()
            errors = proc.stderr.read()
            assert proc.wait() == 0, errors[:1500]
        finally:
            timeout.cancel()
            if proc.poll() is None:
                proc.kill()


def test_synthetic_home_request_and_failed_delivery(pair):
    scope = DeliveryScope.bind(pair[0], room="demo", branch="a",
                               sources=[("chatgpt-official-export-v1", "fiction-room", "fiction-branch")])
    _exercise(EverydayRecall(pair[0], delivery=scope), MENTION)


def test_cross_room_story_delivery(tmp_path):
    gateway = setup_archive(tmp_path, [
        line("A", 1, "周五去取海风画册。"),
        line("B", 2, "因为书店盘点，海风画册改到周六取。"),
        line("C", 3, "海风画册已经拿回来了。"),
    ])
    _exercise(EverydayRecall(gateway, story_turns=True, delivery=story_scope(gateway, "demo", "a")),
              "海风画册后来怎么样了？")


def _exercise(reader, question):
    module = Path(os.environ["ECHO_HOME_CONTEXT_MODULE"]).resolve(strict=True)
    program = """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const {chatView,requestFor,MAX_BYTES,ROOM_MODELS}=await import(process.argv[1]);
const {q,offer}=JSON.parse(readFileSync(0,'utf8'));
const bundle=offer.quotes.map(({role,text,recorded_at},n)=>({ref:n+1,role,quote:text,recorded_at,verified:false}));
assert.equal(bundle.length,3);
const formats=new Set();
for(const model of ROOM_MODELS){
 const settings={model,instructions:'Synthetic lab',query:q,transcript:[],context:{limit:2,profile:''},recent:true};
 const view=chatView(settings);
 const request=requestFor(view);
 assert.equal(request.model,model);
 assert.notEqual(Array.isArray(request.input),Array.isArray(request.messages));
 formats.add(Array.isArray(request.input)?'input':'messages');
 const messages=request.input??request.messages;
 const user=messages.at(-1);
 assert.equal(user.role,'user');
 const orig=JSON.parse(user.content);
 const attach=(r,max)=>{
   const out=structuredClone(r);
   (out.input??out.messages).at(-1).content=JSON.stringify({...orig,echo_evidence:bundle,
     echo_use:offer.use,same_event_confirmed:offer.audit.same_event_confirmed,
     same_person_confirmed:offer.audit.same_person_confirmed});
   return Buffer.byteLength(JSON.stringify(out))<=max?out:r;
 };
 const result=attach(request,MAX_BYTES);
 const msg=JSON.parse((result.input??result.messages).at(-1).content);
 assert.equal(msg.question,q);
 assert.deepEqual(msg.evidence,orig.evidence);
 assert.deepEqual(msg.echo_evidence,bundle);
 assert.equal(msg.echo_use,'prior_words_only');
 if(offer.reason==='story_mentions'){
   assert.equal(msg.same_event_confirmed,false);
   assert.equal(msg.same_person_confirmed,false);
 }
 assert(!JSON.stringify(result).includes(offer.receipt));
 assert(!JSON.stringify(result).includes('record_id'));
 assert(!JSON.stringify(result).includes('expected_content_sha256'));
 assert(!(result.instructions??result.messages[0].content).includes(bundle[0].quote));
 assert.equal(attach(request,Buffer.byteLength(JSON.stringify(request))),request);
}
assert.deepEqual(formats,new Set(['input','messages']));
console.log(JSON.stringify(ROOM_MODELS));
"""
    pending=[]
    def lines():
        for n in range(1,4):
            yield json.dumps(dict(text=question,room="demo",branch="a",turn=n))
            if pending:
                yield json.dumps(dict(receipt=pending[-1]["receipt"],room="demo",branch="a",turn=n))
                yield json.dumps(pending.pop())
    pipe=host_lines(reader,lines())
    tested_models = None
    for ok in (False, True):
        ticket=next(pipe)
        assert set(ticket)=={"receipt","needs_target"}
        pending.append(dict(receipt=ticket["receipt"],delivered=ok))
        verified=next(pipe)
        assert verified["permitted"]
        offer=verified["offer"]
        run=subprocess.run(["node","--permission",*("--allow-fs-read="+str(p) for p in _context_files(module)),
                            "--input-type=module","-e",program,module.as_uri()],
                           input=json.dumps(dict(offer=offer,q=question)),capture_output=True,text=True,timeout=12)
        assert run.returncode==0,run.stderr[:450]
        models = json.loads(run.stdout)
        assert len(models) == len(set(models)) >= 2
        if tested_models is not None:
            assert set(models) == tested_models
        tested_models = set(models)
        assert next(pipe)=={"accepted":True}
    assert next(pipe)["audit"]["reason_for_hold"]=="already_delivered"
