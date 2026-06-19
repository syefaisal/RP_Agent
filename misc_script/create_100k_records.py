# Change 1000 to 10000

import json, random, copy
from datetime import datetime, timedelta

def main():
    with open('edge_cases.jsonl') as f:
        templates = [json.loads(l) for l in f if l.strip()]

    names = ['Taylor','Jordan','Alex','Riley','Casey','Morgan','Sam','Drew','Dana','Chris']
    properties = ['Oak Ridge Apartments','Sunset Ridge','Maple Grove','Elm Court']
    interests = [['pool','fitness'],['rooftop','parking'],['gym','dog park'],['concierge'],
                ['coworking','lounge'],[]]
    target_length_of_records = 1000000
    records = []
    for i in range(target_length_of_records):
        r = copy.deepcopy(random.choice(templates))
        r['task_id'] = f'synthetic_{i:05d}'
        r['input']['profile']['first_name'] = random.choice(names)
        r['input']['property_name'] = random.choice(properties)
        r['input']['profile']['amenity_interest'] = random.choice(interests)
        days = random.randint(10, 120)
        move = (datetime.now() + timedelta(days=days)).strftime('%Y-%m-%d')
        r['input']['move_date_target'] = move
        records.append(json.dumps(r))

    with open(f'synthetic_{target_length_of_records}.jsonl', 'w') as f:
        f.write('\n'.join(records))
    print(f'Generated {target_length_of_records} records → synthetic_{target_length_of_records}.jsonl')

if __name__=="__main__":
    main()