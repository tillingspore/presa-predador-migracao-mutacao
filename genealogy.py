#!/usr/bin/env python3
"""Read-only queries of an individual-history SQLite database."""
import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing


def query(connection, sql, parameters=()):
    return [dict(row) for row in connection.execute(sql, parameters)]


def inspect(path, action='summary', identifier=None, limit=10):
    path=Path(path).resolve()
    if path.is_dir():
        path=path/('results.sqlite' if (path/'results.sqlite').exists() else 'individuals.sqlite')
    if not path.is_file():
        raise ValueError('Informe individuals.sqlite ou a pasta de uma réplica; cada banco tem seus próprios IDs.')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=5)) as connection:
        connection.row_factory=sqlite3.Row
        connection.execute('PRAGMA query_only=ON')
        metadata=query(connection,'SELECT * FROM run')[0]
        if metadata['schema_version'] not in (1,2,3):
            raise ValueError('Versão de genealogia não suportada')
        result={'database':str(path),'run':metadata}
        result['identity'] = ({'experiment_id': metadata['experiment_id'], 'replica_id': metadata['replica_id']}
                              if metadata['schema_version'] >= 3 else None)
        if metadata.get('track_individuals') == 0:
            result['note']='Histórico individual não foi habilitado; consulte population, lineage_population e diversity.'
        if action=='summary':
            result['counts']=query(connection,'''SELECT trophic,COUNT(*) total_born,
                SUM(death_tick IS NOT NULL) total_dead,SUM(death_tick IS NULL) alive,
                COALESCE(SUM(death_cause=1),0) natural_deaths,COALESCE(SUM(death_cause=2),0) predation_deaths
                FROM individuals GROUP BY trophic''')
            result['lineages']=query(connection,'SELECT trophic,COUNT(*) count FROM species GROUP BY trophic')
            result['movements']=connection.execute('SELECT COUNT(*) FROM movements').fetchone()[0]
            result['longest_completed_lives']=query(connection,'''SELECT id,species_id,trophic,parent_id,observed_lifetime
                FROM individual_lifetimes WHERE death_tick IS NOT NULL ORDER BY observed_lifetime DESC,id LIMIT ?''',(limit,))
            result['oldest_survivors_censored']=query(connection,'''SELECT id,species_id,trophic,parent_id,observed_lifetime
                FROM individual_lifetimes WHERE death_tick IS NULL ORDER BY observed_lifetime DESC,id LIMIT ?''',(limit,))
            result['longest_lineage_observations']=query(connection,'SELECT * FROM species_stats ORDER BY observed_persistence DESC,id LIMIT ?',(limit,))
        elif action=='individual':
            found=query(connection,'SELECT * FROM individual_lifetimes WHERE id=?',(identifier,))
            if not found:
                raise ValueError('Indivíduo não encontrado neste banco')
            result['individual']=found[0]
            if metadata['schema_version'] >= 3:
                result['individual'].update(query(connection,'SELECT experiment_id,replica_id,individual_key,parent_key,species_key,killer_key FROM individual_identity WHERE id=?',(identifier,))[0])
            result['traits']=query(connection,'SELECT resource,k FROM traits WHERE species_id=? ORDER BY resource',(found[0]['species_id'],))
            result['offspring_count']=connection.execute('SELECT COUNT(*) FROM individuals WHERE parent_id=?',(identifier,)).fetchone()[0]
            result['offspring']=query(connection,'SELECT id,species_id,birth_tick,death_tick FROM individuals WHERE parent_id=? ORDER BY birth_tick,id LIMIT ?',(identifier,limit))
            result['movement_count']=connection.execute('SELECT COUNT(*) FROM movements WHERE individual_id=?',(identifier,)).fetchone()[0]
            result['first_movements']=query(connection,'SELECT * FROM movements WHERE individual_id=? ORDER BY tick LIMIT ?',(identifier,limit))
            ancestors=[]
            current=found[0]['parent_id']
            while current is not None and len(ancestors)<limit:
                ancestor=query(connection,'SELECT id,parent_id,species_id,birth_tick,death_tick FROM individuals WHERE id=?',(current,))[0]
                ancestors.append(ancestor); current=ancestor['parent_id']
            result['ancestors']=ancestors
            result['more_ancestors']=current is not None
        else:
            found=query(connection,'SELECT * FROM species_stats WHERE id=?',(identifier,))
            if not found:
                raise ValueError('Linhagem não encontrada neste banco')
            result['species']=found[0]
            result['traits']=query(connection,'SELECT resource,k FROM traits WHERE species_id=? ORDER BY resource',(identifier,))
            result['descendant_lineages']=query(connection,'SELECT * FROM species WHERE parent_species_id=? ORDER BY origin_tick,id LIMIT ?',(identifier,limit))
        result['notes']=['trophic: 1=presa, 2=predador; death_cause: 1=natural, 2=predação',
                         'Tempo em passos: tick/(side*side); sobreviventes têm vida censurada à direita.',
                         'Espécie é uma linhagem operacional; não comprova especiação biológica.',
                         'Listas limitadas; consulte SQL para análises completas.']
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('summary','individual','species'))
    parser.add_argument('database',type=Path)
    parser.add_argument('--id',type=int)
    parser.add_argument('--limit',type=int,default=10)
    args=parser.parse_args()
    if not 1<=args.limit<=1000:
        parser.error('--limit deve estar entre 1 e 1000')
    if args.action!='summary' and (args.id is None or args.id<1):
        parser.error('--id positivo é obrigatório para individual/species')
    try:
        print(json.dumps(inspect(args.database,args.action,args.id,args.limit),ensure_ascii=False,indent=2))
    except (OSError,ValueError,sqlite3.Error) as error:
        parser.exit(1,f'Erro: {error}\n')


if __name__=='__main__':
    main()
