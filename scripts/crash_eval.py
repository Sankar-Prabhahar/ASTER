"""Crash-consistency injection: kill ASTER mid-workflow AFTER the `act` step checkpointed,
resume, and verify the external action is not duplicated (audit log must not grow).
Workflow: infer -> act(create_ticket) -> infer (slow second model call = kill window).
"""
import json, os, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
WF = ROOT / "examples" / "crash_test.ast"
AUDIT = ROOT / ".aster" / "actions" / "audit.jsonl"
CK = ROOT / ".aster" / "crash-ckpts"

def audit_lines():
    return len(AUDIT.read_text().strip().split("\n")) if AUDIT.exists() and AUDIT.read_text().strip() else 0

def main():
    WF.write_text('''
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
schema Analysis { summary: Text confidence: Float[0.0, 1.0] }
workflow crashy(email: Text) -> Json {
    budget { timeout: 120s }
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 }
    let created = act support.create_ticket { input: ticket approval: required idempotency_key: email }
    let analysis = infer local { input: email instruction: "Summarize briefly." output: Analysis temperature: 0.0 }
    return created
}
''')
    env = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:8080",
           "ASTER_MODEL": "qwen2.5-0.5b-instruct", "ASTER_APPROVE_ACT": "1"}
    before = audit_lines()
    proc = subprocess.Popen([BIN, "run", str(WF), "--input", "fixtures/ticket.json", "--checkpoint-dir", str(CK)],
                            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Poll checkpoint until the act node (ToolCall) is recorded completed, then kill hard.
    ckfile = None; killed = False
    deadline = time.time() + 180
    while time.time() < deadline:
        if CK.exists():
            for f in CK.glob("*.json"):
                try:
                    d = json.loads(f.read_text())
                    comp = d.get("completed", {})
                    # act node is the ToolCall; find via graph shape: completed count >= 3 with a Json ticket result
                    ckfile = f
                    if any(isinstance(v, dict) and "ticket_id" in v for v in comp.values()):
                        proc.kill(); killed = True; break
                except Exception:
                    pass
        if killed: break
        if proc.poll() is not None: break
        time.sleep(0.25)
    if proc.poll() is None and killed:
        proc.kill()
    out = proc.communicate()
    mid_audit = audit_lines()
    # Resume from checkpoint
    p2 = subprocess.run([BIN, "run", str(WF), "--input", "fixtures/ticket.json", "--resume-from", str(ckfile)],
                        capture_output=True, text=True, env=env, timeout=600, cwd=str(ROOT))
    after = audit_lines()
    res = {"killed_after_act_checkpoint": killed, "audit_before": before, "audit_after_kill": mid_audit,
           "audit_after_resume": after, "duplicate_actions": after - mid_audit,
           "resume_rc": p2.returncode, "resume_ok": p2.returncode == 0}
    (ROOT / "fixtures" / "crash_eval_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("resume stdout:", p2.stdout[:300])

if __name__ == "__main__":
    main()
