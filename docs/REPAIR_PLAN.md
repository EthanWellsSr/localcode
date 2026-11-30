# Implementation Plan: `/repair` Command

## Objective
Implement a conversational `/repair <command>` slash command in `localcode` that allows the agent to iteratively fix failing shell commands using an automated "Observe-Diagnose-Fix-Verify" loop.

## User Experience
1. **Trigger:** User enters `/repair <shell_command>` in the interactive REPL (e.g., `/repair pytest`).
2. **Execution:** The agent runs the command.
3. **Failure Handling:** If the command returns a non-zero exit code:
   - The agent analyzes the `stderr`/`stdout` to identify the root cause.
   - The agent uses `search` and `read_file` to investigate the relevant code.
   - The agent proposes an `edit_file` or `write_file` to fix the issue.
   - The user approves/rejects the edit via the standard approval flow.
4. **Verification:** Upon approval, the agent applies the fix and automatically re-runs the original command.
5. **Termination:** The loop continues until the command succeeds or `MAX_REPAIR_ATTEMPTS` (default: 5) is reached.

## Technical Implementation Details

### 1. State Management (`localcode.py`)
- Add a `RepairSession` state to the main loop/REPL class.
- Store:
    - `original_command`: The initial command to verify.
    - `retry_count`: Current attempt number.
    - `mode`: A flag to indicate the agent is in "Repair Mode" (influences how it processes responses).

### 2. Command Parsing
- Update the input handler in `localcode.py` to recognize the `/repair` prefix.
- Extract the shell command following the prefix.

### 3. The Repair Loop (Core Logic)
Implement the following logic within the main interaction loop:
1. **Step: Execute.** Call `self.bash(original_command)`.
2. **Step: Inspect.** If `exit code != 0`, feed the command output (the `out` string from `bash`) back into the model's context as a "System/Tool Result" indicating a failure.
3. **Step: Prompt Model.** The model's next turn must be a tool call (`search`, `read_file`, `edit_file`, etc.) to address the error shown in the output.
4. **Step: Apply & Loop.** After the model's edit is approved and applied, re-run the `original_command`.

### 4. Constraints & Safety
- **Max Attempts:** Hard-cap the loop at 5 attempts to prevent infinite loops and excessive token usage.
- **Standard Approvals:** Use the existing `self.confirm` logic for all `edit_file` and `write_file` calls during repair. Do **not** bypass user approval even in repair mode.
- **Scope:** Only allow `bash` commands that are "safe" or explicitly allowed by the current `auto` mode settings.

## Files to Modify
- `localcode.py`:
    - Define `MAX_REPAIR_ATTEMPTS`.
    - Modify the command parsing logic to handle `/repair`.
    - Implement/Update the REPL loop to manage the `RepairSession` state.
    - Ensure `bash` output is correctly routed back to the model during the repair loop.

## Success Criteria
- Running `/repair <command>` successfully fixes a simple syntax error in a file and terminates with a success message.
- The agent does not enter an infinite loop if the command continues to fail.
- The user maintains full control via the standard approval system.
