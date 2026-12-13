"""只读整理既有PLCA计数，生成逐批、逐实验及方法均值诊断，不运行模型。"""
import csv,io,json,tarfile,statistics
from pathlib import Path


def write_csv(path,rows):
    """按记录字段写入可直接分析的CSV。"""
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    """严格验证计数守恒，仅使用20组正式记录，不混入短程。"""
    folder=Path('outputs/第二阶段归档/PLCA诊断');folder.mkdir(parents=True,exist_ok=True)
    original=Path('outputs/第二阶段实验');results=json.loads((original/'comparison.json').read_text());batches=[];runs=[]
    with tarfile.open(original/'原始日志与结果.tar.gz') as tar:
        for run in results['runs']:
            name=Path(run['path']).name
            member='ist-stage2-fixed-20261213-r02/exploration/'+name+'/pseudo_quality.jsonl'
            rows=[json.loads(s) for s in tar.extractfile(member).read().decode().splitlines()]
            assert len(rows)==79 and sum(x['groups'] for x in rows)==10000
            for x in rows:
                assert x['corrected_group_correct']-x['raw_group_correct']==x['group_wrong_to_right']-x['group_right_to_wrong']
                batches.append(dict(corruption=run['corruption'],method=run['method'],**x))
            fields=['groups','views','raw_group_correct','corrected_group_correct','raw_view_correct','corrected_view_correct','group_wrong_to_right','group_right_to_wrong','view_label_changes']
            total={k:sum(x[k] for x in rows) for k in fields}
            assert total['views']==80000
            runs.append(dict(corruption=run['corruption'],method=run['method'],**total,group_net_correct=total['group_wrong_to_right']-total['group_right_to_wrong'],raw_group_accuracy_percent=100*total['raw_group_correct']/total['groups'],corrected_group_accuracy_percent=100*total['corrected_group_correct']/total['groups'],group_delta_percentage_points=100*(total['corrected_group_correct']-total['raw_group_correct'])/total['groups'],view_change_percent=100*total['view_label_changes']/total['views'],final_eight_accuracy_percent=run['accuracy_percent']))
    means=[]
    for method in ['Original','Ours','Ours-Prototype','Ours-Residual','Ours-Covariance']:
        group=[x for x in runs if x['method']==method]
        means.append(dict(method=method,scenarios=4,mean_wrong_to_right=statistics.mean(x['group_wrong_to_right'] for x in group),mean_right_to_wrong=statistics.mean(x['group_right_to_wrong'] for x in group),mean_net_correct=statistics.mean(x['group_net_correct'] for x in group),raw_group_accuracy_percent=statistics.mean(x['raw_group_accuracy_percent'] for x in group),corrected_group_accuracy_percent=statistics.mean(x['corrected_group_accuracy_percent'] for x in group),group_delta_percentage_points=statistics.mean(x['group_delta_percentage_points'] for x in group),view_change_percent=statistics.mean(x['view_change_percent'] for x in group)))
    write_csv(folder/'逐批计数_1580行.csv',batches);write_csv(folder/'20组PLCA前后对比.csv',runs);write_csv(folder/'方法均值.csv',means)
    (folder/'diagnostics.json').write_text(json.dumps(dict(runs=runs,averages=means),indent=2))
    lines=['# 既有PLCA诊断数据说明','','本次仅整理现有20组正式产物，未运行新增GPU实验或开发算法。逐批共1580条，含每组79批和16张尾批；每组10000个原样本、80000个视图。逐批原样本数加权后统计，四扰动均值不冒充多随机种子统计。','','|方法|平均错→对数|平均对→错数|平均净纠正数|PLCA前%|PLCA后%|变化/百分点|','|---|---:|---:|---:|---:|---:|---:|']
    for x in means:lines.append(f"|{x['method']}|{x['mean_wrong_to_right']:.2f}|{x['mean_right_to_wrong']:.2f}|{x['mean_net_correct']:+.2f}|{x['raw_group_accuracy_percent']:.4f}|{x['corrected_group_accuracy_percent']:.4f}|{x['group_delta_percentage_points']:+.4f}|")
    lines+=['','## 可用字段与口径','','- `group_wrong_to_right`：PLCA前错误、校正后正确的原样本分组数。','- `group_right_to_wrong`：原先正确、校正后错误的原样本分组数。','- 两者差值严格等于校正后正确数减去校正前正确数，已对全部1580批校验。','- `view_label_changes`：视图级argmax标签变化数，另有视图级校正前后正确数。','- 分组预测沿用已有history.record_quality口径：校正前对八视图与类别展平取最大；校正后对原始概率乘校正标签后取最大。不替换成平均概率。','- 最终八视图准确率另来自适应后模型的独立评估，与在线PLCA伪标签正确率不是同一指标。','','## 数据限制','','现有正式记录是逐批聚合计数，并未保存全程逐样本的PLCA前后类别、置信度、特征及近邻矩阵。因此不能恢复完整类别混淆矩阵、所有原样本的置信度轨迹或把每次邻居变化与最终纠错逐样本对应。`错→对+对→错`也不等于全部分组标签变化数，因为遗漏了错类变成另一错类。','','短程捕获包含指定批次的soft、pseudo及FAISS特征/距离/索引，可用于局部机制分析；不与全程正式计数合并，也不根据最终预测CSV倒推在线伪标签。真实标签仅用于诊断，不参与训练。','']
    (folder/'PLCA诊断说明.md').write_text('\n'.join(lines));print(json.dumps(means,indent=2))

if __name__=='__main__':main()
