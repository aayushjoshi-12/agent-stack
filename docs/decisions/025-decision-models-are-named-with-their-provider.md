# 025 Decision models are named with their provider and switched with /model

Status: accepted (P63)

## Context
Auto mode asks a decision model for a verdict when its rules cannot settle a call. These models
answer a typed question (`choice`, `noul`, `score`) on OpenRouter's Decisions API, not chat
completions, so `init_chat_model` cannot build them. The first name for one was
`decisions:<openrouter id>`. It hid the provider, and it could only be changed by restarting.
`openrouter:<id>` cannot mean a decision model, because it already names an OpenRouter chat
model, and a chat model is also allowed as the auto model.

## Decision
- A decision model is `decision:<provider>:<model>`, next to the chat model's `provider:model`.
  Example: `decision:openrouter:google/gemini-decision-1`. Only `openrouter` is a decision
  provider today. Another provider is refused with an error that says so, and adding one is a
  branch in `build_decision_model`.
- The old `decisions:<id>` is still read as `decision:openrouter:<id>`.
- `/model` takes either kind of name. A `decision:` name switches auto mode's model from its
  next gated call on, and any other name switches the main model. This works the same in the
  TUI, Telegram and the web, because the routing is in `Application.set_model`. The web also
  has a picker filled from OpenRouter's list of decision models.

## Consequences
- In a probe on 2026-12-10, 42 of the 47 decision models OpenRouter listed answered auto mode's
  question unchanged. The others refuse it with a 400 error (one is extraction-only, one takes
  only `noul` questions, one is not serverless). Auto mode then asks the user, as for any error.
- The confidence cut-offs (allow over 0.5, deny at 0.7 or more) were tuned on Jev. Other models'
  confidences are not on the same scale, so a switch can make auto mode more or less strict.
- The switch lasts until a restart, like the main model's. `AGENT_STACK_AUTO_MODEL` sets the
  model at startup.
