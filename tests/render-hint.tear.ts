import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Action = { op: "call" | "pipe"; name: string };
const script = host<ScultaSession, Action, string>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { op, name }) {
    const prefix = op === "pipe" ? "p = box(1,1,1) | " : "";
    try {
      s.eval(prefix + name + "()");
      return "accepted";
    } catch (err) {
      const message = String(err);
      if (!message.includes("accepted:")) return "missing alternatives";
      const camera = message.includes("sculta render --camera frame.json");
      if (name === "bevell") return !camera && message.includes("did you mean 'bevel'") ? "ok" : "lost typo hint";
      if (message.includes("did you mean")) return "misleading spelling suggestion";
      return camera && message.includes("lights") ? "ok" : "missing render guidance";
    }
  },
  close: s => s.free(),
});

export default test<Action, undefined, { script: typeof script }>({
  id: "render-hint",
  hosts: { script },
  maxSteps: 1,
  choices: () => (["call", "pipe"] as const).flatMap(op =>
    ["lamp", "sun", "area_light", "bevell"].map(name => choice<Action>({ op, name }))),
  act(w, a) { w.hosts.script.send(a); },
  reply(_w, _event, result) { expect(result, "camera-light-guidance").toEqual("ok"); },
});
