# Windows 实验任务与数据回传

## 在跳板机启用

适用于一台 Windows 跳板机、一个登录账户和一个常驻窗口。需要 Python 3.9 或更高版本及 Windows 的 `py` 启动器。等待旧窗口空闲后按 Ctrl+C，在 `vllm-experiment-worker` 目录执行

```powershell
git pull --ff-only
.\tools\a.cmd
```

如果访问 GitHub 需要指定代理，在第二条命令后加 `-ApiProxy http://代理主机:端口`。运行时只使用 HTTPS API，Git 的代理设置不会自动传给 Python。未显式设置时使用已保存的代理或 Python 默认代理。

首次在本机隐藏输入 GitHub PAT。令牌所属账号须拥有私有仓库 `vllm-experiment-results`，该仓库需要 Contents 读写权限。不要把令牌放进命令、仓库或日志。通过队列读取、回执分支读取和首次心跳写入检查后，程序使用当前 Windows 用户的 DPAPI 加密保存令牌。换令牌时用 `.\tools\a.cmd -Renew`。

安装会更新原来的 `vLLM Experiment Worker` 登录任务并立即启动。只需在更新代码时再次安装。旧版 Git 入口仍保留，运行旧安装器会切回 Git 模式。

## 可选的自动更新

旧版没有自动更新入口。首次启用时等实验、查询和回传都结束，关闭空闲的常驻窗口，在跳板机的 `vllm-experiment-worker` 目录确认分支是 `ysy/experiment-queue`，执行一次

```powershell
cmd /c "git pull --ff-only && tools\a.cmd -AutoUpdate"
```

以后由发布者指定版本，跳板机每 5 分钟通过现有 GitHub API 检查。普通推送不会触发部署。查看私有仓库 `worker-status` 分支下 `worker.json` 的 `release.commit` 确认运行版本。`waiting-for-idle` 表示已下载、等待空闲，`rolled-back` 表示新版本启动检查未通过、旧版本已恢复，`check-failed` 表示检查或下载失败、稍后重试。

1. 发布者先将测试通过的 worker 代码推到 `pptbtRpggo/vllm` 的 `ysy/experiment-queue`。按下表选择命令，把生成的 JSON 原样写到私有结果仓库 `worker-queue` 分支对应文件。该文件只含提交号和固定文件清单的 SHA256。仅向受信任的维护者授予发布和任务写入权限。
2. 更新器检查提交来自上述分支且包含当前版本，再按提交号下载清单中的 worker 文件并校验内容。实验期间只准备候选版本。当前任务、只读查询及上传全部完成并核验后，旧进程主动退出。切换前再次确认发布记录，取消发布会继续使用旧版。
3. 新进程先验证 PowerShell 参数、实验包和数据版本，通过后才允许领取任务。启动检查失败会退回原版本，失败版本不重复尝试。修复后发布新提交。已经开始执行的任务失败按原规则记入回执，不自动回滚或重跑。

| 心跳中的更新协议 | 发布命令 | 私有分支中的文件 |
| --- | --- | --- |
| 有 `release.commit`，无 `release.protocol` | `.venv/bin/python tools/experiment_release.py --legacy-manifest` | `worker_release.json` |
| `release.protocol = 2` | `.venv/bin/python tools/experiment_release.py --manifest` | `worker_release_v2.json` |

两种协议均能通过 worker 更新获得按任务选择 vLLM 源码的能力。协议 2 将 `experiment_release.py` 纳入发布校验。任务启动路径固定，每一代从已验证的版本目录加载对应的更新管理逻辑。通过 `release.updater_commit` 可核对使用的版本。启动失败会恢复原版本，安装器和 Windows 登录任务不会被远程替换。

旧安装只读取八个文件，无法替换其固定的启动程序。如需升级更新器本身，等实验、查询和回传结束，使用上面的 `-AutoUpdate` 命令安装一次协议 2。**单独更新实验源码无需这次重装**。要关闭自动更新，等空闲后关闭窗口，执行 `.\tools\a.cmd` 恢复普通 API 安装。

### 017 和两项吞吐实验期间预约升级

已启用第一版自动更新的跳板机可在仓库另开一个窗口，保留原窗口，执行一次

```powershell
cmd /c "git pull --ff-only && tools\b.cmd"
```

看到 `ARMED V2` 后保留两个窗口，保持账号登录和机器唤醒。预约器在独立目录校验新版，等待 017 和两项 throughput 任务都有与最终状态匹配的上传回执。失败回执也算终态。旧 worker 收到同版本的本地预约后，还会等待查询、实验及上传全部结束，再主动退出。预约窗口随后用原 Windows 登录任务启动新版，启动失败且任务已停止时恢复旧配置。不会终止实验或重跑任务。

`STARTED V2` 表示新版通过本地启动检查。确认远程心跳有 `release.protocol = 2` 且 `release.updater_commit` 与发布版本一致。这个一次性入口专用于上述三项任务。未执行预约的机器继续使用原有安装方式。

## 为新实验指定 vLLM 源码

在开发机确认心跳 `source_updates = 1`。要测试的提交应已推送到 `ysy/hetero-pp-v023` 且包含原冻结版本。在包含该提交的开发仓库根目录使用完整提交号。以下命令仅在提交计划时使用，跳板机不需要再手动拉代码。

```bash
git fetch origin ysy/hetero-pp-v023
rev=$(git rev-parse FETCH_HEAD)
.venv/bin/python tools/experimentctl.py --repo "$repo" --apply submit job-plan-new-001 plan.json --source "$rev"
```

仅新建的 `matrix` 和 `profile` 任务支持 `--source`。省略参数沿用冻结版。控制器绑定提交号及源码摘要，跳板机通过 GitHub API 复用未变文件，只读取新增或修改的内容。校验覆盖 `vllm/` 和 `examples/online_serving/hetero_pp/` 的路径、执行权限与文件内容。数据校验失败直接停止。未提交的修改、模型权重、镜像和镜像内编译的扩展不会随包更新。

任务使用固定样本，在独立目录内重新打包为 `source.tar` 和外层 `bundle.tgz`，通过 SSH 传输，校验、解压后启动服务。双机收到同一份包。现有部署和已排队的提交号保持不变。核对心跳 `live.source`、`live.source_sha256` 以及 `source-verified` 和 `uploaded` 回执。需要回到原版本时给新任务省略 `--source` 即可。

## 从开发机下发实验计划

跳板机安装完成后，开发机用已登录的 gh 读取私有结果仓库。看到心跳里有 `project_tasks: 1` 才能提交。下面的命令都在开发机运行。把 OWNER 换成私有结果仓库的账户名。

```bash
repo=OWNER/vllm-experiment-results
.venv/bin/python tools/experimentctl.py --repo "$repo" status
.venv/bin/python tools/experiment_plans/pp_sweep.py pair --cards 3 3 \
  --split 14 8 12 64 96 --split 27 12 96 > plan.json
.venv/bin/python tools/experimentctl.py submit job-plan-pair-001 plan.json
```

上面只预览。每个 `--split` 后的第一个值是第一张卡的层数，后面是这次部署要测的并发。示例只测双机均分四组和 27/1 两组。单机用 `local --cards 3 5`。同一计划可指定多种分层，每种只部署一次。每组使用 100 条独立预热和固定的 150 条正式样本。并发上限 100 来自预热样本数。未指定卡号时会预检并选择空闲卡。

仅需补哪几组就写哪几组。没有计划外的自动补测。计划生成脚本在开发机运行，可按需修改或替换，支持通过标准输入传入 JSON。跳板机只消费计划数据，执行经过版本校验的实验流程。没有开放内联 shell。需要新执行逻辑时，通过上面的版本发布流程更新，不用手动拉取每个计划。

实际提交、单独查询及取消分别使用下面的命令。每行独立操作，按需选择。

```bash
.venv/bin/python tools/experimentctl.py --repo "$repo" --apply submit job-plan-pair-001 plan.json
.venv/bin/python tools/experimentctl.py --repo "$repo" --apply query job-plan-check-001 inventory 55
.venv/bin/python tools/experimentctl.py --repo "$repo" --apply query job-plan-check-002 live_status 53
.venv/bin/python tools/experimentctl.py --repo "$repo" --apply cancel job-plan-pair-001
```

控制器只更新私有 `worker-queue` 分支的 `tasks/current.json`，按文件版本写入并读回确认。同一 ID 重试不会重复排队。新计划使用不同的 `job-plan-*` ID。任务领取、运行、回传是三个不同阶段，请分别看 `current_task`、`live` 和 `worker-receipts` 的回执及清单。续跑队列优先，新的模型任务串行，独立查询最多同时两条。

运行时约每 10 秒检查取消请求。指定任务的压测和服务就绪检查可中断，传包、设备预检和归档需等当前操作返回。取消后保留已完成的组，清理该轮自己启动的服务与客户端，成功清理后回执为 `status=interrupted` 和 `cancelled=true`。等待中的计划被取消后不再领取。其他任务不受影响。

### 双机 PP 实验并行

支持最多四对双机 PP 实验。每对在两台主机各使用一张卡。给固定输出、显式指定设备和 token 预算的双机并行计划设置不同的 `pair_lane`。通道号与卡号独立。心跳中 `pair_lanes` 表示上限，`live_experiments` 中的卡号、端口和实验阶段反映实际运行情况。

| pair_lane | API 端口 | Master 端口 |
| --- | --- | --- |
| 1 | 18087 | 29687 |
| 2 | 18187 | 29787 |
| 3 | 18287 | 29887 |
| 4 | 18387 | 29987 |

等心跳显示 `pair_lanes = 4` 后再提交使用第四通道的计划。通道或指定的卡冲突时，任务排队等待。自动选卡时，运行程序会给选中的实体卡加锁。手动启动的服务和普通串行任务仍然独占实验通道。

## 在旧版实验运行期间单独查询

若 `api-6` 正在压测，保留原窗口，在跳板机同一账号的另一个终端进入 `vllm-experiment-worker` 后执行

```powershell
git pull --ff-only
.\tools\q.cmd
```

这个窗口每 30 秒通过 SSH 读取 53 上本轮 EvalScope 的预热和正式日志，也适用于双机压测。它只跟踪启动时识别到的实验，不领取任务、不重装服务、不发推理请求。日志没有给出计数时，窗口只显示可读的阶段、日志大小或服务状态。进度条中的完成数不代表成功数，最终以汇总为准。

首次观察和后续变化通过原窗口的 outbox 回传，文件名含 `-progress-`。两份报告至少间隔 90 秒，上一份未确认时只在本机显示。实验结束后查询窗口自行退出。在查询窗口按 Ctrl+C 只关闭查询。

## 实验运行中补传

不要关闭现有窗口。用同一 Windows 账户在 worker 仓库另开终端，执行

```powershell
git pull --ff-only
.\tools\u.cmd
```

新版补传窗口第一行包含 `api-7, part size 32 KiB`。旧版补传进程需要单独退出后再启动新版，保留原实验窗口。遇到 403 时，查看补传日志中失败的是文件分块、目录树还是提交。

补传只读取已完成的任务回执和 outbox 中写完的文件。它不启动实验、不改运行状态、不调用 SSH 和 Docker，也不重装常驻程序。它优先上传推荐分层和小文件。每份文件读回并校验后才写入本地确认记录。遇到单文件错误时，其他文件照常上传。服务端明确要求等待或限流时，会暂停整个上传队列。

实验仍在运行时请保持两个窗口打开。所有任务结束且积压清空后，补传窗口显示 Backfill complete 后退出。补传日志在 %LOCALAPPDATA%\vllm-experiment-worker\backfill.log。关闭补传窗口后可再次执行同一命令。新版能读回旧版分块清单。旧版心跳在下次扫描之前可能仍显示上传错误。

当前实验结束后，若需让原常驻程序也使用新版上传逻辑，可在空闲时按上节步骤更新。不要在有实验运行时重装。

## 查看状态与结果

私有仓库需要提前准备好以下三个分支。该模式只使用这三个分支，不扫描旧仓库中积压的文件。

| 分支 | 文件 | 含义 |
| --- | --- | --- |
| `worker-queue` | `experiment_queue.json`、`edgeshard_queue.json`、`edgeshard_resume_queue.json` | 每 15 秒检查一次，通过 ETag 跳过未变化的内容 |
| `worker-status` | `worker.json` | 实验期间约每 30 秒更新，空闲时约每 60 秒更新。网络重试可能延迟更新 |
| `worker-receipts` | `results/`、`data/`、`manifests/` | 任务回执、完整日志、可选 TTFT 文件、手动数据与校验清单 |

队列是 JSON 数组。每项包含唯一的 `id`（例如 `job-smoke-010`）、`commit`（代码分支上的 40 位提交号）和 `parameters` 对象。普通队列支持已安装的 `smoke`、`inventory`、`recent_experiments` 和 `live_status`。只有 `inventory` 允许额外的布尔参数 `include_55`。任务只调用已安装的固定功能，不能指定任意脚本或命令。可选的版本发布独立于任务队列。

同一个常驻窗口可以运行最多四对双机 PP 实验或一个串行实验，另有两个只读查询和一个文件上传通道。队列轮询和心跳各自独立。已保存任务或已有远端回执的 ID 不会重跑。异常退出时，未完成任务记作 `interrupted` 并回传。需要再执行时使用新 ID。任务结果为 `passed`、`failed`、`interrupted` 或 `needs-review`。窗口显示 `Verified` 才表示文件已从远端读回并通过核验。断网保留本地数据，恢复后自动重试上传。

## 运行中修复 api-7 的查询参数

如果查询在 SSH 之前报 `AmbiguousParameterSet`，保留常驻窗口，用同一账号在跳板机新开终端，进入 `vllm-experiment-worker` 的 `ysy/experiment-queue` 分支，执行一次

```powershell
cmd /c "git pull --ff-only && tools\fixq.cmd"
```

常驻程序只轮询任务，单独执行 `git pull` 不会更新已安装的副本。这个命令核对安装目录和新旧脚本的 SHA256，用无效主机名在本机验证参数解析，随后备份并替换查询入口。出现 `QUERY FIX OK` 表示下次查询会加载修复版。它不会重启实验，也不会重跑已失败的查询。实机验证须使用新的查询 ID。

## 压测过程中查看进度

等旧实验结束、窗口空闲后再更新。确认 `worker.json` 显示 `api-7` 后才下发新查询。旧版本无法识别 `live_status`。

先看心跳中的 `experiment` 和 `live`。排队启动的实验会显示当前阶段、开始时间、已选卡和可用的本轮日志末尾。每个日志的 `mtime` 是最后写入时间，`sampled_at` 是读取时间。数据会随心跳发送，无需等待大文件上传。预热和正式压测分别显示 `warmup` 与 `eval`。若 EvalScope 输出进度条，`live.progress.completed` 表示已完成数。没有可识别的进度时该字段不可用。最终以两个阶段各自的汇总和 `counts_verified` 为准。

要同时查看 53、55 的运行状态，在私有分支 `worker-queue` 的 `experiment_queue.json` 数组中追加两项，每次使用新的 ID。下面的提交号是预装的实验源码版本。

```json
[
  {
    "id": "job-status-53-001",
    "commit": "4640839f3975e935d1e3b2eddf5de58252c0f65f",
    "parameters": {"action": "live_status", "host": "53"}
  },
  {
    "id": "job-status-55-001",
    "commit": "4640839f3975e935d1e3b2eddf5de58252c0f65f",
    "parameters": {"action": "live_status", "host": "55"}
  }
]
```

查询只读取本轮指定机器的容器状态、进程名、日志末尾和 NPU 使用情况。无运行中的队列实验时查询会失败，不会连接历史任务。查看 `active_queries`、`last_queries` 和 `worker-receipts` 下的 `results/查询ID.log`。查询成功只说明检查完成，实验结果单独记录。

## 查看启动配置和同目录模型

已经运行 API 常驻窗口时，可以在更新后的仓库另开一个终端运行一次检查，无需停止旧窗口或重新输入令牌。

```powershell
git pull --ff-only
.\tools\m.cmd
```

该命令只读检查三台实验主机。它保留模型路径的大小写和空格，从近期实验启动记录中提取本机模型目录，在同级目录和两个常用模型根目录下检查一层 `config.json`。返回的 `text_layers` 优先取 `text_config.num_hidden_layers`，否则取顶层层数。`vision_config=yes` 表示声明了视觉配置。记录不会包含完整命令、完整配置或模型权重。未保存的历史、动态构造的路径或链接可能无法识别。

一次性检查会把结果放进已有的 `outbox`，由常驻窗口自动回传。部分机器失败也会保留其余报告。若要让后续私有队列的 `recent_experiments` 任务也包含这些信息，等旧窗口空闲后按 Ctrl+C，运行一次 `.\tools\a.cmd` 安装最新版。旧版 Git 模式不回传路径。

## 手动回传实验数据

把已经写完的文件移到下列目录。目录内的普通文件会自动上传到私有仓库，上传后保留原件。不要放入密钥或无关文件。

```text
%LOCALAPPDATA%\vllm-experiment-worker\outbox
```

只读顶层文件。多个文件可先打包。大文件复制时先用 `.part` 扩展名，复制完成后再改回原名。符号链接、子目录、隐藏名称和临时后缀会跳过。每个文件按内容的 SHA-256 分开存储，修改后上传为新版本。

单个文件超过 32 KiB 会按顺序分块。补传大文件和常驻程序上传大归档时，在原私有回执分支依次用 Contents API 创建分块，最后写入清单。中断后按内容核对并复用已传分块，不覆盖不同内容。没有清单的分块不代表完整文件。还原时使用 `worker-receipts` 的原始文件，检出时关闭自动换行转换。将下面的清单路径替换为实际路径，输出目录不要有同名文件。

```powershell
py -3 .\tools\restore_experiment_files.py C:\receipts\manifests\清单.json C:\restored
```

脚本按清单还原每个文件并核对字节数和 SHA-256。任务回执也可以使用 `results\任务ID.manifest.json` 核验。

常驻日志位于 `%LOCALAPPDATA%\vllm-experiment-worker\worker.log`。启动失败看同目录的 `scheduler-error.log`。若出现 `PROXY-CONNECT-403`，说明代理拒绝建立连接。`GITHUB-403` 表示返回了含 GitHub 请求编号的拒绝响应。`HTTP-403` 的来源尚不能确定。

## 自动执行 Qwen2-VL 的 EdgeShard 实验

按开头步骤安装一次，心跳显示 `api-7` 和 `vlm_source` 后，跳板机会在登录状态下自动领取私有分支 `worker-queue` 的 `edgeshard_queue.json`。跳板机需要能免交互 SSH 到实验机。每轮无需再打开窗口。安装时会固定源码、数据和执行脚本。运行时只校验并使用本地安装包，更新实验代码需要重新安装。

该文件是独立的 JSON 数组。每个任务使用一个所有队列中都没有用过的 ID，commit 必须等于心跳中的 vlm_source。只允许以下固定参数。

| 参数 | 可用值 |
| --- | --- |
| action | vlm_edgeshard |
| topology | local（53 双卡）、pair（53 和 55 各一卡）、both（依次执行两种） |
| stage | check（只校验安装包）、profile（只采样并推荐分层）、full（采样后再跑均分和推荐分层的压测） |

每次只运行一个实验。先用 npu-smi 选择空闲卡，再逐卡用服务镜像验证设备初始化和张量计算。可用卡不足会保存检查日志并退出。手工入口和自动任务共用本地锁。

双机采样时，53 正常结束并读出推荐分层后，控制器主动关闭本轮 55 的后台 worker。采样期间每 30 秒检查一次两端的日志，内容变化时回传末尾 4 KiB，结束后再回传完整文件。

若旧任务在等待双机 worker 退出时失败，两份采样均已完成但没有开始压测，可以将新任务放在同一私有分支的 `edgeshard_resume_queue.json`。旧版不会领取。保留原任务目录和 outbox。使用新的任务 ID，参数为 `action=vlm_edgeshard`、`topology=both`、`stage=resume`、`resume_from`（原任务 ID）和 `archives`（`local` 与 `pair` 分别为原单机采样包和双机 53 诊断包的 SHA-256）。校验失败或原卡不可用时停止，不会自动重采或换卡。

## 固定 150 条样本的断点续跑

新版心跳带有 `fixed_sample_resume: true`。仅新版会读取私有 `worker-queue` 分支中的 `edgeshard_continue_queue.json`。升级前先等旧窗口空闲，按 Ctrl+C 关闭，再按上方「可选的自动更新」安装一次。保留原来的本地任务目录和 outbox。

新任务沿用原 `resume` 参数和两份 profile 的 SHA-256，增加 `eval_count=150` 和 `completed`。后者按旧任务 ID、组名、实测归档的 SHA-256 逐级填写，如 `{"job-previous":{"local-equal-8":"对应的64位小写摘要"}}`。列全已验证组，不能重复。只接受相同数据、卡号、分层、采样包及固定样本，且预热 100 条、正式 150 条全部成功并已归档的组。核对失败会中止。核对成功后查看 `groups-reused.json`，整套分层都已测完时连服务也会跳过。

切换服务前主端会等待旧连接释放，包括 TIME_WAIT。单机检查 API 端口 18087，双机还检查主端口 29687。最多等待 120 秒，超时保留诊断，不终止占用端口的进程。

## 可选的手工入口

保留原有 API 常驻窗口。在跳板机的 worker 仓库另开 PowerShell 运行以下命令。

```powershell
git pull --ff-only
.\tools\v.cmd
```

该本地入口使用现有 SSH 登录配置，只连接 53 和 55，不通过队列执行脚本。请保持窗口打开。训练集和评测集已随 vLLM 一起放在 examples/online_serving/hetero_pp/data/mixed_v2。打包直接读取本地 Git 对象，不访问 SOW 仓库，无需额外配置。程序校验文件摘要，经 SSH 向各自独立的新目录传输固定提交的源码及数据，不传模型权重。

先在 53 单机双卡、再在 53 与 55 各一卡，以 14/14、1/7 和 1/14 核心比例执行原有 Docker 入口的 --profile。每个拓扑按 prefill latency 推荐一次，32 条预热和 64 条采样均来自训练集。推荐结果只作为候选。

正式压测使用 EvalScope，纯文本聊天输入，正常 EOS，上限 1024 token。每轮先用训练集末 100 条预热，再测独立评测集 400 条。同一拓扑固定用相同卡。单机比较并发 8 到 12 和 16 到 24，双机比较 8 到 12 和 64 到 96。均分测两档，推荐测提高 50% 后的档位。推荐恰好为均分时复用同次结果。两种部署均先核对可见空闲卡，重启前不抢占其他任务。

查看常驻窗口回传的 vlm- 开头的文件。每个拓扑的 recommendation 保存层数，实际延迟看相应 eval 目录，warmup 只用于预热。needs-review 表示成功请求数需要人工复核。失败保留运行目录和已有回执，重新执行会新建一轮实验。
