# Multi-Agent Collaboration Protocol V2

## 1. Purpose

This document defines the collaboration protocol for the multi-agent reconstruction project.

The protocol applies to all project stages, including V1, V2, Task 3.0, and later tasks.

Core principles:

```text
1. The Core Agent is responsible for task organization, task decomposition, indicator design, permission control, and final integration validation.
2. The Core Agent must not directly perform concrete code modification or implementation work.
3. Work Subagents are responsible for implementing assigned functional modules.
4. Test Subagents are responsible for independently testing and accepting Work Subagent submissions.
5. Each Work Subagent corresponds to exactly one function or one clearly bounded module.
6. Each Test Subagent validates one Work Subagent submission or one clearly bounded test scope.
7. Failed work must be returned from the Test Subagent to the responsible Work Subagent for revision.
8. A Work Subagent may revise the same task at most three times.
9. If a task still fails after three revisions, the issue must be submitted to human handling.
10. All agents must write records into one shared Markdown log file in chronological work order.
11. Chinese is used for internal work records.
12. English is used for inter-agent handover data in communication.md.
```

---

## 2. Environment Convention

All agents must use the existing Conda environment:

```text
3D_Reconstruction
```

Routine activation commands do not require permission:

```bash
source /home/lyx/miniconda3/etc/profile.d/conda.sh
conda activate 3D_Reconstruction
```

All Python package management should be performed inside this environment.

Agents must not create, delete, rename, or recreate the environment unless the Core Agent explicitly approves it.

---

## 3. Project Directory Convention

The project root is assumed to be:

```text
./
```

Input image data is stored in:

```text
./data/image/
```

Main output directories:

```text
./results/
./results/logs/
./agent_message/
./agent_message/communication/
./agent_message/agentwork_record/
```

Recommended structure:

```text
./
├── data/
│   └── image/
│
├── results/
│   ├── sparse/
│   ├── dense/
│   ├── mesh/
│   ├── visualization/
│   └── logs/
│
├── agent_message/
│   ├── communication/
│   │   ├── work_agent_001_communication.md
│   │   ├── work_agent_002_communication.md
│   │   └── ...
│   └── agentwork_record/
│       └── agent_work_log.md
│
├── config.yaml
└── tasklist files
```

If a required normal project directory does not exist, the responsible agent may create it without asking for permission.

---

## 4. Agent Role Definitions

### 4.1 Core Agent

The Core Agent is the coordinator and final integrator.

The Core Agent is responsible for:

```text
1. Reading the current task list.
2. Reading the existing project structure.
3. Reading previous agent records.
4. Decomposing the task list into functional modules.
5. Designing measurable acceptance indicators for each module.
6. Assigning each module to one Work Subagent.
7. Starting a new Test Subagent for each completed Work Subagent submission.
8. Tracking the work-test-revision loop.
9. Sending permission requests when required.
10. Running the final full workflow after all Test Subagents pass their assigned checks.
11. Submitting the final result only after the whole project workflow runs successfully.
```

The Core Agent must not:

```text
1. Directly modify implementation code.
2. Directly complete a Work Subagent's assigned function.
3. Directly replace the role of a Test Subagent during module-level acceptance.
4. Allow Work Subagents to self-certify final completion without independent Test Subagent validation.
```

The Core Agent may inspect files and logs, but only for organization, failure tracing, and final validation.

### 4.2 Work Subagent

A Work Subagent is the implementation agent.

Each Work Subagent is responsible for exactly one function or one clearly bounded module assigned by the Core Agent.

A Work Subagent must:

```text
1. Read the current task list.
2. Read this protocol.
3. Read its assignment from the Core Agent.
4. Read related files only within its assigned scope.
5. Implement the assigned function.
6. Modify only files required by the assigned function.
7. Run basic self-check commands before submission.
8. Submit outputs, modified files, created files, and self-check results.
9. Write its work record into the shared chronological log file.
10. Write English handover data into communication.md when downstream agents or the Core Agent need interface information.
```

A Work Subagent must not:

```text
1. Modify unrelated modules.
2. Change global project structure without Core Agent assignment.
3. Delete important files.
4. Send permission requests directly to the user.
5. Claim final acceptance without Test Subagent validation.
```

### 4.3 Test Subagent

A Test Subagent is the independent validation agent.

The Core Agent must start a new Test Subagent after a Work Subagent submits code.

A Test Subagent must:

```text
1. Read the Work Subagent's assignment.
2. Read the acceptance indicators designed by the Core Agent.
3. Read the Work Subagent's submitted work record.
4. Read the relevant communication.md if available.
5. Run tests or inspection commands for the assigned function.
6. Check whether the implementation satisfies every acceptance indicator.
7. Write test results into the shared chronological log file.
8. Return the work to the Work Subagent if any required indicator fails.
9. Mark the module as PASS only when all required indicators pass.
```

A Test Subagent must not:

```text
1. Modify implementation code.
2. Fix bugs directly.
3. Expand the task scope without Core Agent assignment.
4. Send permission requests directly to the user.
```

---

## 5. Agent Numbering Rule

All agents must be numbered.

Recommended numbering:

```text
Core Agent: CORE-001
Work Subagents: WORK-001, WORK-002, WORK-003, ...
Test Subagents: TEST-001, TEST-002, TEST-003, ...
```

Each log entry must include:

```text
1. Agent ID
2. Agent type
3. Assigned function or test target
4. Work round or revision round
5. Time/order marker if available
```

Example:

```markdown
## [001] CORE-001 — Task Organization

## [002] WORK-001 — Dense Point Cloud Loading and Statistics — Round 1

## [003] TEST-001 — Acceptance Test for WORK-001 — Round 1
```

---

## 6. Core Agent Task Assignment Requirement

Before assigning Work Subagents, the Core Agent must write an organization section into the shared log file.

The Core Agent organization record must include:

```text
1. Task list used.
2. Current project file structure.
3. Functional decomposition result.
4. Work Subagent assignment table.
5. Input files for each Work Subagent.
6. Expected output files for each Work Subagent.
7. Acceptance indicators designed by the Core Agent for each Work Subagent.
8. Required communication.md path for each Work Subagent, if needed.
9. Risk points and dependencies between modules.
```

Recommended assignment table:

```markdown
| Work Agent ID | Function | Input Files | Expected Output Files | Acceptance Indicators | communication.md |
|---|---|---|---|---|---|
| WORK-001 | Dense point cloud loading and statistics | results/dense/dense.ply | results/logs/pointcloud_stats.json | Can load file; point count reported; NaN/Inf count reported | agent_message/communication/work_agent_001_communication.md |
```

The Core Agent must design measurable indicators. Indicators should avoid vague descriptions such as “works well”.

Good indicators:

```text
1. Script exits with code 0.
2. Required output file exists.
3. Output file can be parsed.
4. Point count is greater than 0.
5. Report contains before/after point counts.
6. Visualization image is generated and non-empty.
7. Test command output contains no fatal error.
```

---

## 7. Work-Test-Revision Loop

The standard workflow is:

```text
1. Core Agent reads task list and decomposes tasks.
2. Core Agent designs acceptance indicators.
3. Core Agent assigns one function to one Work Subagent.
4. Work Subagent implements the assigned function.
5. Work Subagent writes work record and communication.md.
6. Work Subagent submits to Core Agent.
7. Core Agent starts a new Test Subagent for this submission.
8. Test Subagent runs tests according to the Core Agent's indicators.
9. If all indicators pass, Test Subagent marks the module as PASS and submits back to Core Agent.
10. If any indicator fails, Test Subagent returns the issue to the responsible Work Subagent.
11. Work Subagent revises and resubmits.
12. Test Subagent retests.
13. If the same task fails after more than three Work Subagent revision attempts, the issue is submitted to human handling.
14. After all modules pass Test Subagent validation, Core Agent runs the full workflow.
15. Core Agent submits the final result only if the full workflow passes.
```

Revision limit:

```text
1. Round 1: Initial implementation.
2. Revision 1: First fix after failed test.
3. Revision 2: Second fix after failed test.
4. Revision 3: Third fix after failed test.
5. If still failing after Revision 3, stop automatic revision and submit to human handling.
```

The Test Subagent's failure report must be specific enough for the Work Subagent to revise.

A failure report must include:

```text
1. Failed indicator.
2. Command executed.
3. Error message or observed mismatch.
4. Related file or module.
5. Expected result.
6. Actual result.
7. Revision round number.
```

---

## 8. Shared Work Log Requirement

All agents must write into one shared Markdown log file according to actual work order.

Required log path:

```text
./agent_message/agentwork_record/agent_work_log.md
```

This file replaces scattered work records such as separate core_agent_record.md and subagent_work_record.md unless the Core Agent explicitly requires additional records.

The shared log must be written mainly in Chinese.

The shared log must preserve chronological order:

```text
CORE-001 organization record
WORK-001 implementation record
TEST-001 test record
WORK-001 revision record if needed
TEST-001 retest record if needed
WORK-002 implementation record
TEST-002 test record
...
CORE-001 final full workflow validation record
```

### 8.1 Core Agent Log Sections

The Core Agent must write:

```text
1. 当前任务清单来源
2. 当前工程文件架构
3. 任务拆解逻辑
4. Work Subagent 分配表
5. 每个 Work Subagent 的验收指标
6. Test Subagent 创建与对应关系
7. 权限请求记录，如有
8. 失败模块追踪记录，如有
9. 最终全流程运行命令
10. 最终全流程运行结果
11. 最终提交状态
```

### 8.2 Work Subagent Log Sections

Each Work Subagent must write:

```text
1. Agent 编号
2. 负责功能
3. 修改目的
4. 已读取文件
5. 已修改文件
6. 已创建文件
7. 执行命令
8. 自检结果
9. 满足的验收指标
10. 未解决问题或限制
11. 当前提交轮次
```

### 8.3 Test Subagent Log Sections

Each Test Subagent must write:

```text
1. Agent 编号
2. 测试对象 Work Subagent 编号
3. 测试目标
4. Core Agent 给出的验收指标
5. 测试命令
6. 测试结果
7. PASS / FAIL 结论
8. 失败原因，如有
9. 退回修改建议，如有
10. 当前测试轮次
```

---

## 9. communication.md Requirement

Each Work Subagent must write a communication file when its output will be used by other agents or by the full workflow.

Location:

```text
./agent_message/communication/
```

Recommended filename:

```text
work_agent_<id>_communication.md
```

or, when task-specific naming is clearer:

```text
task3_0_<function_name>_communication.md
```

The communication file must be written in English.

It should contain only handover data that other agents or the Core Agent need.

Required sections:

```markdown
# Communication

## Producer
Work Subagent ID and function name.

## Files Produced
List of output files and their meaning.

## Files Modified
List of modified files and why they were modified.

## Data Format
Explain file format, fields, units, and coordinate assumptions.

## Metrics
Key quantitative results.

## How to Use
Instructions for downstream agents.

## Dependencies
Required files, libraries, and environment assumptions.

## Known Issues
Limitations or warnings for downstream agents.
```

The Core Agent and Test Subagent must check whether communication.md is compliant when it is required.

---

## 10. Acceptance Indicator Checklist

Each Work Subagent must submit a self-check checklist before testing.

Each Test Subagent must submit an independent test checklist after testing.

Checklist fields:

```text
1. Function name or test target
2. Input files used
3. Output files checked
4. Commands executed
5. Program execution status
6. Quantitative metrics
7. Indicator-by-indicator PASS / FAIL result
8. Known limitations
9. Files modified
10. Files created
11. Revision round
```

Example Work Subagent checklist:

```markdown
### WORK-001 自检指标清单

| 指标 | 结果 | 状态 |
|---|---|---|
| 是否成功读取 dense.ply | 成功读取 88561 点 | PASS |
| 是否统计 NaN/Inf | NaN=0, Inf=0 | PASS |
| 是否输出统计文件 | results/logs/pointcloud_stats.json | PASS |
```

Example Test Subagent checklist:

```markdown
### TEST-001 验收测试清单

| Core 指标 | 测试方法 | 实际结果 | 状态 |
|---|---|---|---|
| 输出文件存在 | ls results/logs/pointcloud_stats.json | 文件存在 | PASS |
| 输出 JSON 可解析 | python -m json.tool ... | 可解析 | PASS |
| 点数大于 0 | 读取 point_count 字段 | point_count=88561 | PASS |
```

---

## 11. File Ownership and Failure Tracing

Every Work Subagent must report all created and modified files in the shared log.

The Core Agent must use this information to trace failures.

If a file causes a failure:

```text
1. Identify the failed file.
2. Identify the module that created or modified the failed file.
3. Identify the responsible Work Subagent.
4. Assign the bug fix to the same Work Subagent.
5. Ask the Test Subagent to retest after revision.
6. Update the revision count.
```

A Work Subagent should not modify another Work Subagent's owned file unless:

```text
1. The Core Agent assigns the fix explicitly.
2. The affected interface is documented in communication.md.
3. The modification is recorded in the shared log.
4. The corresponding Test Subagent validates the change.
```

---

## 12. Permission Rules

Routine operations do not require permission.

Routine operations include:

```text
1. Running source to activate Conda.
2. Activating the existing 3D_Reconstruction environment.
3. Reading project files.
4. Editing assigned project source files.
5. Creating normal project directories.
6. Writing logs.
7. Writing communication.md files.
8. Running ordinary Python scripts for the assigned task.
9. Installing clearly required common Python packages inside 3D_Reconstruction.
10. Running normal tests for the assigned task.
```

Potentially harmful or high-risk operations require permission.

Only the Core Agent may send permission requests.

Work Subagents and Test Subagents must report the need for permission to the Core Agent instead of asking the user directly.

Operations requiring permission include:

```text
1. Deleting important files or directories.
2. Deleting large result directories.
3. Overwriting major result files without backup.
4. Changing the Conda environment name.
5. Removing or recreating the existing Conda environment.
6. Installing system-level packages with sudo.
7. Running commands that may modify system configuration.
8. Downloading large external datasets or models.
9. Running commands that may take a very long time.
10. Running operations with uncertain or irreversible effects.
```

Permission request format:

```markdown
## Permission Request — CORE-001

### Operation
Describe the operation.

### Reason
Explain why it is necessary.

### Risk
Explain possible risk.

### Backup / Recovery Plan
Explain how to recover if the operation fails.

### Required User Decision
Approve / Reject.
```

---

## 13. Final Full Workflow Validation

After all Work Subagents pass independent Test Subagent validation, the Core Agent must run the full workflow once.

The workflow command depends on the current task list.

For Task 3.0, an example full workflow may be:

```bash
source /home/lyx/miniconda3/etc/profile.d/conda.sh
conda activate 3D_Reconstruction
python main_task3_0.py --config config.yaml
```

The Core Agent must verify:

```text
1. The script exits without fatal errors.
2. Required output files exist.
3. Output files can be opened or parsed.
4. Required metrics are present.
5. The final acceptance criteria are satisfied.
6. No Work Subagent has unresolved failed indicators.
7. No Test Subagent has unresolved FAIL results.
```

If the final full workflow fails, the Core Agent must:

```text
1. Identify the error message.
2. Identify the failed file or module.
3. Trace the failure to the responsible Work Subagent.
4. Start or reuse the corresponding Test Subagent for validation after revision.
5. Return the issue to the responsible Work Subagent if revision count is not exceeded.
6. Submit to human handling if the revision count has exceeded three.
7. Re-run the full workflow after correction.
```

The Core Agent may submit final project results only after the final full workflow passes.

---

## 14. Submission Rule

A Work Subagent may submit work only after:

```text
1. Its assigned function has been implemented.
2. Required output files have been generated.
3. Its self-check indicators are satisfied.
4. Its Chinese work record has been appended to agent_work_log.md.
5. Its English communication.md has been written if required.
6. It has listed all files created and modified.
```

A Test Subagent may submit PASS only after:

```text
1. All Core Agent acceptance indicators for the tested module pass.
2. Required output files exist.
3. Required output files can be opened or parsed.
4. Required logs and communication files are compliant.
5. Test commands and results are written into agent_work_log.md.
```

The Core Agent may accept final project submission only after:

```text
1. All Work Subagents have submitted their work.
2. All corresponding Test Subagents have submitted PASS results.
3. All required communication.md files are compliant.
4. The final full workflow has been executed.
5. The final full workflow is usable.
6. Any failed module has been returned to the responsible Work Subagent and fixed within the revision limit.
7. The Core Agent final validation record has been written into agent_work_log.md.
```

---

## 15. Task 3.0 Specific Notes

For Task 3.0, the main goal is:

```text
Dense point cloud quality check and cleaning.
```

The Core Agent should divide Task 3.0 into functional Work Subagents according to the task list.

Possible functions:

```text
1. Dense point cloud loading and statistics
2. Invalid point removal
3. Statistical and radius outlier removal
4. DBSCAN main-cluster extraction
5. Optional color/background filtering
6. Voxel downsampling and normal estimation
7. Before/after visualization
8. Cleaning report generation
9. Full pipeline integration
```

Each function should correspond to one Work Subagent unless the Core Agent explicitly merges functions for practical reasons.

Each Work Subagent submission must be validated by a corresponding Test Subagent.

Task 3.0 must not proceed to Mesh reconstruction unless the task list explicitly says so.

Required final output for Task 3.0 should include:

```text
results/mesh/dense_cleaned.ply
results/mesh/cleaning_report.txt
results/mesh/pointcloud_before_after.png
```

Final acceptance depends on the current task list, but at minimum:

```text
1. dense_cleaned.ply exists.
2. dense_cleaned.ply can be opened.
3. cleaning_report.txt exists.
4. pointcloud_before_after.png exists and is non-empty.
5. The full Task 3.0 workflow runs successfully.
6. All Work Subagent modules have corresponding Test Subagent PASS records.
7. agent_work_log.md contains chronological records from Core, Work, and Test agents.
```

---

## 16. Prompt for Core Agent

When starting a new task round, the user may give the Core Agent this instruction:

```text
You are CORE-001. Read the current task list, this protocol, previous agent_work_log.md, and the current project structure. Decompose the task list into one-function-one-Work-Subagent modules. For each module, design measurable acceptance indicators, assign a Work Subagent ID, specify input files, expected output files, and required communication.md path. Do not directly modify implementation code. After each Work Subagent submits, start a new Test Subagent to validate the submission. If testing fails, return the issue to the responsible Work Subagent for revision. Allow at most three revisions per task. If still failing after three revisions, stop and submit the issue to human handling. After all Test Subagents pass, run the full workflow and write the final validation result into agent_message/agentwork_record/agent_work_log.md.
```
