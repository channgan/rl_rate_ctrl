# Training rules

仓库 `channgan/rl_rate_ctrl`。可自动推送的维护分支为 `main`，仅按下方「联测与交付」执行。维护仿真训练代码和验证方法。保留实验基线，不把训练输出、模型和临时运行目录混入源码提交。

## 联测与交付

- 独立改动只验证受影响部分。跨模块、变更接口或配套时，查相关仓库、实际使用方、固定版本、交付记录与回退点。按任务复用分支和 PR，先本地联测，记录实际加载、差异和未测项。未验收不合入，组合变化补测。交接后再按授权清理。
- 只在任务明确需要交付、本地和远端已有同名维护分支、用途一致、只含本次改动且验证与联测要求满足时，才允许自动快进该维护线。只读、本地、暂缓任务不推。临时分支共享、新建分支、合入、删除、部署和发布分别按明确授权执行。
- 写前查工作区、上游、实际推送地址、远端最新 SHA 和差异。地址不唯一、目标不明、分叉或夹杂其他改动时保留现场，无法判断再问。显式指定同名目标，API 校验旧 SHA，先子仓后父仓，写后回读并交接版本、验证结果和下一步。禁强推、镜像、批量推送、写上游和历史快照。

Read TRAINING_PARAMETERS.md before changing training, rewards, targets, or phase settings.
Only the current 9-observation / 3-torque native PX4 control interface is supported by the public entry point.
Do not start training unless explicitly requested. Verify running processes and logs instead of inferring status from this document.
Keep generated assets, checkpoints, logs and local runtime paths outside Git.
Update the parameter document whenever the user approves a configuration change.
