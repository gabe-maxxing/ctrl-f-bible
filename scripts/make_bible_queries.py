"""Author-written Bible evaluation set. Each ref is checked against KJV text by scripts/check_bible_queries.py."""
import json
Q = [
# ---- literal: KJV wording appears in the gold verses
("L01","literal","in the beginning God created the heaven and the earth",["Genesis 1:1"]),
("L02","literal","the Lord is my shepherd I shall not want",["Psalms 23:1"]),
("L03","literal","Jesus wept",["John 11:35"]),
("L04","literal","God so loved the world that he gave his only begotten Son",["John 3:16"]),
("L05","literal","let there be light",["Genesis 1:3"]),
("L06","literal","vanity of vanities all is vanity",["Ecclesiastes 1:2","Ecclesiastes 12:8"]),
("L07","literal","a soft answer turneth away wrath",["Proverbs 15:1"]),
("L08","literal","charity suffereth long and is kind",["1 Corinthians 13:4"]),
("L09","literal","beat their swords into plowshares",["Isaiah 2:4","Micah 4:3"]),
("L10","literal","am I my brother's keeper",["Genesis 4:9"]),
("L11","literal","the wages of sin is death",["Romans 6:23"]),
("L12","literal","to every thing there is a season",["Ecclesiastes 3:1"]),
("L13","literal","man shall not live by bread alone",["Matthew 4:4","Luke 4:4"]),
("L14","literal","the truth shall make you free",["John 8:32"]),
("L15","literal","a time to be born and a time to die",["Ecclesiastes 3:2"]),
("L16","literal","our Father which art in heaven hallowed be thy name",["Matthew 6:9","Luke 11:2"]),
("L17","literal","the race is not to the swift nor the battle to the strong",["Ecclesiastes 9:11"]),
("L18","literal","pride goeth before destruction",["Proverbs 16:18"]),
("L19","literal","faith hope charity these three",["1 Corinthians 13:13"]),
("L20","literal","eye for eye tooth for tooth",["Exodus 21:24","Leviticus 24:20","Deuteronomy 19:21","Matthew 5:38"]),
# ---- paraphrase: modern wording, few shared content words
("P01","paraphrase","someone helps an injured stranger lying by the road",["Luke 10:30-35"]),
("P02","paraphrase","a shepherd kid takes down a huge soldier with a rock",["1 Samuel 17:48-51"]),
("P03","paraphrase","a prophet ends up inside a sea creature for three days",["Jonah 1:17"]),
("P04","paraphrase","a flood wipes out everyone except one family on a boat",["Genesis 7:17-23"]),
("P05","paraphrase","a young man blows his family money on partying and his dad throws him a feast when he comes back",["Luke 15:13-24"]),
("P06","paraphrase","first miracle at a wedding party where the drinks ran out",["John 2:1-10"]),
("P07","paraphrase","a small lunch ends up feeding a crowd of thousands",["Matthew 14:17-21","Mark 6:38-44","Luke 9:13-17","John 6:9-13"]),
("P08","paraphrase","he strolled across the lake at night and his friends thought he was a ghost",["Matthew 14:25-27","Mark 6:48-50","John 6:19"]),
("P09","paraphrase","looking back at the destroyed city cost her her life",["Genesis 19:26"]),
("P10","paraphrase","the city fortifications came down after a week of marching and horn blasts",["Joshua 6:15-20"]),
("P11","paraphrase","a haircut made the strongman weak",["Judges 16:17-19"]),
("P12","paraphrase","a guy survives a night locked up with big cats",["Daniel 6:16-22"]),
("P13","paraphrase","three friends come out of a blazing oven unharmed",["Daniel 3:24-27"]),
("P14","paraphrase","a king suggests cutting a baby in half to find out who the real mom is",["1 Kings 3:24-27"]),
("P15","paraphrase","daylight was extended so an army could finish fighting",["Joshua 10:12-14"]),
("P16","paraphrase","a follower claims three times he never met him and then a bird calls",["Matthew 26:69-75","Mark 14:66-72","Luke 22:55-62","John 18:25-27"]),
("P17","paraphrase","a short rich official goes up a tree to get a look at him",["Luke 19:1-6"]),
("P18","paraphrase","a friend who had been dead for days walks out of the cave",["John 11:39-44"]),
("P19","paraphrase","a talking donkey scolds the man riding it",["Numbers 22:28-30"]),
("P20","paraphrase","jealous siblings sell the youngest into slavery to traders",["Genesis 37:26-28"]),
# ---- relational: query names a person via alias or relation; gold passage uses another name
("R01","relational","Abraham leaves his homeland and family for a land God will show him",["Genesis 12:1-5"]),
("R02","relational","the mother of Samuel weeps and prays at the temple for a son",["1 Samuel 1:10-11"]),
("R03","relational","the brother of Moses makes a golden calf for the people",["Exodus 32:1-4"]),
("R04","relational","the great-grandmother of King David gleans barley in a field",["Ruth 2:2-3"]),
("R05","relational","the father of John the Baptist loses his voice after seeing an angel",["Luke 1:18-22"]),
("R06","relational","Jacob gives his favourite son a fancy coat",["Genesis 37:3"]),
("R07","relational","Paul is blinded by a light on the road to Damascus",["Acts 9:3-9"]),
("R08","relational","the successor of Elijah heals a poisoned spring",["2 Kings 2:19-22"]),
("R09","relational","the father of Solomon dances before the ark",["2 Samuel 6:14-16"]),
("R10","relational","Mordecai's cousin is crowned queen",["Esther 2:17"]),
("R11","relational","Jerubbaal asks for a sign with wet and dry wool",["Judges 6:36-40"]),
("R12","relational","Cephas tries to walk on the water toward Jesus and starts to sink",["Matthew 14:28-31"]),
("R13","relational","the first king of Israel secretly consults a medium",["1 Samuel 28:7-8"]),
("R14","relational","the king who built the temple asks God for wisdom instead of riches",["1 Kings 3:5-13"]),
("R15","relational","Daniel's friends Hananiah, Mishael and Azariah come out of the fire unhurt",["Daniel 3:24-27"]),
("R16","relational","Belteshazzar explains the writing on the wall",["Daniel 5:25-28"]),
("R17","relational","Moses' successor leads the people across the river on dry ground",["Joshua 3:14-17"]),
("R18","relational","the two people who were taken up to God without dying",["Genesis 5:24","2 Kings 2:11"],True),
("R19","relational","both times the waters parted for Israel, under Moses and under his successor",["Exodus 14:21-22","Joshua 3:16-17"],True),
("R20","relational","Abraham's wife finds it funny that she will have a child at her age",["Genesis 18:11-13"]),
]
with open("bible/queries.jsonl","w") as f:
    for q in Q:
        o={"id":q[0],"type":q[1],"query":q[2],"refs":q[3]}
        if len(q)>4: o["need_all"]=True
        f.write(json.dumps(o)+"\n")
# pilot re-creation: the handoff's 3-query smoke test (originals not in handoff)
P=[{"id":"S1","type":"literal","query":"the Lord is my shepherd","refs":["Psalms 23:1"]},
   {"id":"S2","type":"literal","query":"love thy neighbour as thyself","refs":["Matthew 22:39","Mark 12:31","Luke 10:27","Leviticus 19:18","Romans 13:9","Galatians 5:14","James 2:8","Matthew 19:19"]},
   {"id":"S3","type":"paraphrase","query":"someone helps an injured stranger","refs":["Luke 10:30-35"],"oracle_hint":"Samaritan"}]
with open("bible/pilot.jsonl","w") as f:
    for o in P: f.write(json.dumps(o)+"\n")
print(len(Q),"queries")
