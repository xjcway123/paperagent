"""Locate published experiments that explicitly distinguish reference inputs."""
import re


def window(page, role, start, end):
    return {'id':role,'page':page['page'],'text':page['text'][max(0,start):end].strip()}


def reject_reference(scope, parts, url):
    return {'experiment_id':scope,'code':'reference_required',
            'reason':'该实验以人工参考摘要为评分输入，未纳入无参考结果。',
            'evidence_parts':[{'role':part['id'],'label':'有参考实验','page':part['page'],
                               'quote':part['text'],'source_url':url+f"#page={part['page']}"}
                              for part in parts]}


def mixed_experiments(pages, url):
    """Recognize input labels and keep their result rows and definitions separate."""
    comparison=re.compile(r'Reference-free\s+Reference-based\s+((?:[\w-]+\s+){4,12})(?=COH\s)',re.I)
    numeric=r'-?0\.\d+'
    for page in pages:
        text=page['text']
        header=comparison.search(text)
        caption=re.search(r'Table\s+\d+: Each row represents the Spearman.{0,70}human judgments',text,re.I)
        row=re.search(rf'\bCON\s+(QAGS[_-]CNN)\s+((?:{numeric}\s+){{9}})',text,re.I)
        if not (header and caption and row and header.start()<row.start()<caption.start()):
            continue
        labels=header.group(1).split()
        if len(labels)!=9 or labels[:2]!=['GPTScore','BARTScore']:
            continue
        for methods in pages:
            definition=re.search(r'we use the faithfulness-based variant of BARTScore',methods['text'],re.I)
            excluded=re.search(r'All reference-based metrics accept ref and hyp as inputs',methods['text'],re.I)
            group=re.search(r'select three popular reference-free metrics for analysis',methods['text'],re.I)
            if not (definition and excluded and group and group.start()<definition.start()):
                continue
            method=window(methods,'method',group.start(),definition.end()+100)
            human=window(page,'human',caption.start(),caption.end()+140)
            # Preserve the contiguous header, rows, and caption for numeric and column verification.
            result=window(page,'result',header.start(),caption.end()+140)
            result['table_mapping']={'column_labels':labels,'row_values':row.group(2).split(),
                                     'criterion':'CON','dataset':row.group(1),'selected_column':'BARTScore'}
            dataset=row.group(1)
            score=row.group(2).split()[1]
            scope=f'spearman:{dataset}:source-to-hypothesis'
            claim=f'无参考 BARTScore 在 {dataset} 的事实一致性与人工判断的 Spearman 相关系数为 {score}。'
            rejection=reject_reference(f'spearman:{dataset}:reference-to-hypothesis',
                [window(methods,'reference_input',excluded.start()-235,excluded.end()+30),
                 window(page,'reference_columns',header.start(),row.end())],url)
            return scope,{'method':method,'human':human,'result':result},claim,dataset,rejection

    for page in pages:
        text=page['text']
        header=re.search(r'Table\s+\d+: Results on Rank19 and QAGS datasets',text)
        row=re.search(rf'Rank19 Q-CNN Q-XSUM Acc\. Pearson.{{0,650}}?BARTS\s*CORE\s+({numeric})\s+{numeric}',text)
        if not (header and row and header.start()<row.start()):
            continue
        for methods in pages:
            method_text=methods['text']
            ref=re.search(r'recall-based pyramid method, we adopt recall-based BARTS\s*CORE\s*\(h\s*→\s*r\)',method_text)
            free=re.search(r'use faithfulness-based BARTS\s*CORE\s*\(s\s*→\s*h\)',method_text)
            human=re.search(r'Rank19.{0,140}373 triples.{0,160}one correct and one incorrect',method_text)
            if not (ref and free and human):
                continue
            parts={'method':window(methods,'method',free.start()-190,free.end()+30),
                   'human':window(methods,'human',human.start(),human.end()+80),
                   'result':window(page,'result',header.start(),row.end()+35)}
            claim=f'无参考 BARTScore 在 Rank19 的事实一致性评测中，对人工构造的正误摘要对排序准确率为 {row.group(1)}。'
            rejection=reject_reference('recall:pyramid:hypothesis-to-reference',
                [window(methods,'reference_input',ref.start()-78,ref.end()+30)],url)
            return 'accuracy:Rank19:source-to-hypothesis',parts,claim,'Rank19',rejection
    return None
