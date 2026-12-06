"""Lexical normalization and source-checked sign-video dictionary retrieval."""
import re
import json
import hashlib
from functools import lru_cache
from pathlib import Path

ISL_SOURCE = "https://huggingface.co/datasets/silentone0725/Indian_Sign_Language_Data.gov_Rencoded"


def video_sources(root):
    try:
        return json.loads((Path(root) / "data/sign_videos/sources.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=2048)
def _integrity(path, expected_hash, size, modified):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected_hash

ALIASES = {"assist": "help", "assistance": "help", "hurt": "pain", "hurts": "pain",
           "painful": "pain", "physician": "doctor", "telephone": "call",
           "phone": "call", "thank you": "thankyou", "thanks": "thankyou",
           "ur": "your", "u": "you", "pls": "please", "plz": "please"}
ALIASES.update({"restroom": "toilet", "washroom": "toilet", "bathroom": "toilet",
                "medication": "medicine", "medications": "medicine", "meds": "medicine",
                "assisting": "help", "assisted": "help", "assists": "help",
                "mum": "mother", "mom": "mother", "dad": "father",
                "kid": "child", "kids": "children", "buddy": "friend",
                "famished": "hungry", "parched": "thirsty", "sore": "pain",
                "asap": "urgent", "okay": "good", "ok": "good"})
EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
# Explicit project scope: everyday communication and emergency assistance.
VOCABULARY_GROUPS = {
    "Emergency": "help emergency accident ambulance police fire danger safe unsafe stop call rescue trapped lost missing urgent injury injured bleeding blood burn broken fall faint unconscious choke choking breathe breathing oxygen allergy allergic poison snake earthquake flood exit escape alone alert alive dead address location",
    "Health": "doctor nurse hospital clinic pharmacy medicine tablet injection bandage treatment appointment patient sick ill pain fever cough cold vomit vomiting nausea dizzy headache stomachache diarrhea infection wound swelling rash itch weak tired hungry thirsty pregnant pregnancy diabetes asthma heart chest stomach head back arm hand finger leg foot knee ankle neck shoulder eye ear nose mouth tooth teeth tongue skin abdomen temperature test mask wheelchair bed rest sleep",
    "Essentials": "water food toilet bathroom wash soap clean dirty towel clothes shirt trousers dress shoes bag key door window room house home kitchen light electricity gas phone charger battery money cash card wallet ticket document help need want give take bring carry find use open close wait come go sit stand walk run eat drink cook buy pay sleep wake live stay leave move turn look see hear speak say tell ask answer understand repeat show read write work play start finish do have get make know remember forget can cannot not no yes please thankyou sorry hello goodbye welcome good bad again more less enough hot warm cool wet dry hungry thirsty empty full ready now here there this that it all any some other same together",
    "People": "i me my mine you your yours he she we us our they them their am is are was were be been will would should could must may a an the and or but if because to from for of in on at with without into out up down who what where when why how which name age person people man woman boy girl baby child children adult mother father parent parents brother sister son daughter husband wife family friend neighbor teacher student worker driver guard",
    "Food and home": "rice bread milk tea coffee juice fruit apple banana orange vegetable vegetables potato tomato onion salt sugar egg meat fish chicken breakfast lunch dinner cup glass plate spoon bottle chair table blanket fan television computer bus car taxi train station road street traffic travel school office shop market bank park town city village near far left right straight upstairs downstairs floor building lift stairs outside inside front behind beside between across",
    "Time and feelings": "today tomorrow yesterday morning afternoon evening night day week month year time minute hour before after early late soon happy sad afraid scared angry worried anxious anxiety calm hurt love like dislike feel feeling good better worse little big small large fast slow long short new old important necessary difficult easy beautiful busy free need thankyou",
    "Numbers": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty hundred thousand",
}
VOCABULARY_GROUPS.update({
    "More emergency needs": "safety warning alert alarm emergency siren smoke explosion evacuation evacuate shelter crowd panic unconscious consciousness fainting drowning drown suffocation breathless breathlessness seizure seizures convulsion convulsions stroke shock fracture sprain cut scratch bite sting overdose alcohol drunk intoxicated dehydrated dehydration infection infected feverish vomiting nausea bleeding bleed ambulance stretcher paramedic rescuer lifeguard firefighter security assistance violence attack attacked assault abuse harassment kidnapped kidnapping robbery theft thief stolen steal arrest suspect witness victim report complaint weapon knife gun bomb fight fighting crash collision injury firstaid hospitalize admission discharge intensivecare surgery operation anesthesia consent transport contact contacts emergencycontact roadblock landslide lightning thunderstorm cyclone hurricane tsunami powercut blackout leak leakage slippery pavement crossing helmet seatbelt caution wheelchair crutch crutches cane disability deaf blind interpreter sign language communicate communication describe explain signal gestures signlanguage destination directions identity identification belongings valuables passport certificate insurance breathe inhaler insulin glucose diabetic oxygen dressing gauze antiseptic disinfectant bandages cotton thermometer pulse heartbeat pressure diagnosis prescription dosage dose pill pills capsule capsules antibiotic antibiotics allergy allergies allergic reaction treatment checkup consultation recover recovery vaccination vaccine isolation contagious fever cough phlegm sputum chestpain throat sorethroat breath swelling swollen bruise bruises blister bleeding gums hiccup hiccups sweating sweat shiver shivering tremor numb numbness paralysis eyesight hearing vision earache toothache backache stomachache constipation indigestion heartburn acidity sneezing sneeze tiredness fatigue weakness discomfort severe mild moderate sudden continuous dizzy dizziness dizziness unconscious urgency immediate immediately quickly slowly careful carefully protective equipment gloves sanitizer hygiene menstrual menstruation period sanitarypad miscarriage childbirth delivery newborn elderly senior pediatrician dentist surgeon specialist therapist physiotherapy counseling mentalhealth depression stress trauma suicidal suicide selfharm personalcare wellbeing prevention",
    "Everyday actions": "talk talking listen listening watch watching touch touching smell taste choose choosing select decide decision agree disagree accept refuse reject allow permission invite invitation join meet meeting visit visiting return returning arrive arrival depart departure enter entering leaving reach reaching receive receiving send sending sent tell telling told say saying said ask asking asked reply replying request requesting requested order ordering ordered search searching searched locate located searching find finding found lose losing keep keeping kept hold holding held put putting pick picked picking drop dropping dropped push pushing pushed pull pulling pulled lift lifting lifted bend bending stretch stretching climb climbing jump jumping crawl crawling turn turning smile smiling laugh laughing cry crying cried worry worrying shout shouting scream screaming whisper whispering knock knocking ring ringing rang lock locking unlock unlocking turnon turnoff switch repair repairing broken fix fixing cut cutting fold folding unfolded cover covering uncover fill filling refill emptying pour pouring spill spilling spilled mix mixing boil boiling fry frying bake baking heat heating cool cooling freeze freezing clean cleaning sweep sweeping mop mopping wipe wiping wiped dust dusting laundry ironing sew sewing brush brushing bathe bathing shower showering shave shaving wear wearing worn remove removing dress dressing change changing changed share sharing borrow borrowing lend lending lent rent renting own owning save saving spend spending cost costs price prices count counting measure measuring weight weigh weighing compare comparing check checking checked connect connecting disconnect disconnected charge charging charged download upload print printing scan scanning copy copying paste delete deleting cancel cancelled confirm confirmed schedule scheduled plan planning prepare prepared practice learn learning teach teaching taught study studying homework exercise training start starting begin beginning end ending continue continuing pause pausing restart repeat repeating explain explaining explained remember remembered forget forgetting forgotten wait waiting waited need needs want wants understand understood belong belongs help helpful thank welcome apologize apology promise promised trust believe hope wish try trying tried prefer preferred offer offered serve serving served use useful used using possible impossible available unavailable enough complete incomplete correct wrong true false maybe probably certainly really very much many most few several another anything everything nothing something someone anyone everyone nobody somebody somewhere anywhere everywhere nowhere never always sometimes often usually rarely almost already yet still also only even just then than until while since although unless whether neither either both each every except including include exclude together separately separately alone urgent urgently important quickly immediately actually tomorrow yesterday today yesterday now later beforehand afterwards",
    "Household and clothing": "bedroom livingroom balcony terrace roof ceiling wall gate fence garden garage courtyard corridor passage basement address bedroom bedsheet pillow mattress curtain curtains carpet rug sofa stool desk shelf cupboard cabinet drawer wardrobe mirror clock calendar remote radio speaker earphone headphones microphone camera photograph picture photo newspaper book notebook pen pencil eraser ruler paper scissors glue tape envelope stamp letter parcel package box basket bucket mug jug kettle pan pot bowl fork napkin tissue toothbrush toothpaste comb shampoo detergent brush broom dustbin garbage rubbish waste recycling toiletpaper sink tap faucet pipe drain plumbing plumber socket plug wire switch bulb lamp torch flashlight candle match lighter stove oven refrigerator fridge freezer washingmachine dishwasher cooker iron utensils cookware saucepan saucepan lid handle hinge nail screw hammer screwdriver tool tools toolbox ladder rope string chain padlock towel sponge pillowcase quilt mosquito insect mosquito net cockroach pest pesticide ant spider dog cat pet animal animals cow goat sheep horse bird pigeon crow fish bedsheet uniform socks sandals slippers boots belt cap hat jacket coat sweater scarf raincoat umbrella shorts skirt saree sari salwar kurta jeans pocket button zipper zip cotton wool silk cloth fabric diaper nappies jewellery jewelry watch bracelet necklace earring earrings ring rings spectacles glasses lens sunglasses shoestring shoe slippers clean dirty soap facewash perfume deodorant sanitary towel napkins handkerchief laundry washing drying iron laundry basket storage furniture appliance appliances household accommodation apartment rent owner tenant landlord electricitybill waterbill maintenance repair damage damaged dangerous caution electricity meter fuse circuit power supply gascylinder cylinder gasstove fireextinguisher extinguisher",
    "Everyday food": "breakfast lunch dinner snack snacks meal meals groceries grocery shopping vegetable carrot beans peas cabbage cauliflower spinach cucumber pumpkin brinjal eggplant radish beetroot capsicum chilli chili garlic ginger lemon lime coconut coriander curry pepper turmeric spice spices flour wheat grain grains cereal oats porridge lentil lentils dal pulse pulses bean peanut groundnut almond cashew nut nuts walnut raisin date dates fruit mango grapes grape papaya watermelon melon pineapple guava pomegranate strawberry peach pear plum cherries cherry orange banana apple juice lassi buttermilk yogurt yoghurt curd butter cheese paneer cream ghee oil honey jam jelly pickle sauce ketchup vinegar soup salad sandwich biscuit biscuits cookie cookies cake pastry bread toast bun noodles pasta pizza burger chocolate sweet sweets candy sugar salt tea coffee cocoa milk eggs omelette boiled fried cooked uncooked raw ripe unripe fresh stale rotten spicy sour bitter salty tasty delicious tasteless vegetarian nonvegetarian vegan meat mutton beef pork chicken fish seafood prawn prawns shrimp crab protein carbohydrate vitamins vitamin calcium iron nutrition nutritious healthy unhealthy appetite hunger thirst edible inedible allergic foodpoisoning menu restaurant hotel cafe canteen cafeteria dining takeaway parcel delivery waiter waitress chef cook customer bill receipt balance change cash payment tip breakfast lunchtime dinnertime drinkingwater tapwater filteredwater bottledwater kettle bottle can packet container portion serving teaspoon tablespoon gram kilogram litre liter millilitre milliliter half quarter double single small medium large size boil bake roast grill steam fry wash peel chop stir mix knead strain drain squeeze swallow chew digest digestion cooking cookinggas stove flame refrigerator freezing thaw thawing hot cold warm cool temperature burning expired expiry sealed opened packed unpacked reusable disposable plastic paper biodegradable sustainable waste leftover leftovers foodwaste contamination contaminated safe unsafe clean dirty",
    "Travel and services": "auto autorickshaw rickshaw bicycle bike motorcycle scooter truck van lorry jeep pickup vehicle vehicles trafficjam signal trafficlight intersection junction roundabout lane highway motorway bridge tunnel footpath sidewalk zebra crossing busstop platform airport airplane aeroplane flight airline boarding departure arrival passenger seat luggage baggage suitcase backpack conductor pilot captain sailor ferry boat ship harbor harbour port terminal entrance exit queue line counter booking reservation reserved available vacancy occupied fare toll route map navigation compass north south east west northeast northwest southeast southwest local express direct nearby distance kilometer kilometre miles metre meters meter turn straight opposite corner landmark behind ahead forward backward reverse uphill downhill roadside petrol diesel fuel pump puncture tyre tire brake brakes clutch accelerator steering engine battery spark repair mechanic breakdown garage workshop service servicing insurance license licence drivinglicense registration numberplate speed limit speeding slow fast dangerous safely stop halt park parking prohibited sign permit restriction rule fine penalty authority officer inspector constable firestation policestation embassy consulate municipality government council postoffice courier delivery parcel dispatch deliver delivered postage postal electricity water internet broadband network signal connection disconnected password username login logout online offline website app application mobile smartphone telephone cellphone call missedcall voicemail message text sms email video videocall audio volume silent vibrate battery charger charging recharge balance topup debit credit atm transaction withdrawal deposit account interest loan savings transfer payment paytm upi scan qrcode barcode cashless fraud scam suspicious report complaint helpline hotline customer care support operator agent representative office receptionist reception appointment token number date time bank cashier receipt invoice photocopy photograph signature form application proof identity id passport visa permit certificate document documents address verification verified valid invalid expiry expired renew renewal lost found stolen damaged emergency assistance embassy public private open closed opening closing holiday festival weekend weekday monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december season summer winter autumn spring monsoon rain rainy sunshine sunny cloudy fog foggy wind windy snow snowing storm thunder lightning weather climate forecast umbrella raincoat temperature humidity heatwave heatstroke sunscreen sunglasses hat cap scarf gloves blanket sweater coat boots",
    "Social and daily questions": "please thankyou sorry excuse pardon welcome greetings greeting hi hey bye goodbye goodmorning goodnight goodafternoon congratulations congratulation congrats birthday wedding marriage married unmarried single divorced widow widower engagement engaged anniversary celebration festival party invitation guest host visitor relative relatives cousin cousins uncle aunt grandmother grandfather grandparents grandson granddaughter grandchildren nephew niece sibling siblings twin twins stepmother stepfather guardian caretaker caregiver babysitter child children toddler teenager teenage adolescent youth old young elder elderly older younger youngest oldest adult male female gender woman women man men boy boys girl girls baby babies kid kids newborn infant infants friend friends friendship classmate classmates colleague colleagues coworker coworkers boss manager employer employee employees staff principal headmaster headmistress professor lecturer tutor class classroom school college university education lesson lessons subject subjects course exam examination test result marks score grade pass fail certificate degree diploma admission attendance absent present homework assignment project presentation question questions answer answers explain explanation example examples meaning understand misunderstanding understood speak speech language languages english hindi tamil telugu kannada malayalam marathi bengali punjabi gujarati urdu alphabet word words sentence sentences conversation communicate communication interpreter interpreting deaf deafness mute speechless blind blindness disabled disability accessible accessibility hearing hearingaid cochlear sign signs signlanguage gesture gestures practice practicing learning training learner teacher teaching understand understanding slow slower slowly faster repeat repeating again once twice often never always yes no okay ok fine sure agree disagree correct incorrect right wrong polite rude respect respectful patience patient impatient honest honesty truth lie lying promise promises confident confidence shy shame embarrassed embarrassment proud pride surprise surprised scared frightened afraid fear worried worry worry anxiety anxious nervous depressed upset disappointed disappointment excited excitement bored boring confused confusion lonely loneliness relaxed relaxation uncomfortable comfortable satisfied satisfaction dissatisfied cheerful unhappy happiness sadness calm angry anger furious joy joyful grateful gratitude tired exhausted sleepy awake asleep dream dreams nightmare nightmares hungry thirsty full empty pain painful hurt hurting need wish desire want wants preference favorite favourite choose choice choices permission permitted forbidden allow allowed deny denied possible impossible ability able unable cannot can could should would may might must will shall ought whose whom where when what which why how because reason cause effect before after during until since while although however but and or nor neither either both all any each every some few many much less more most least enough too very really quite almost nearly exactly about approximately around only just even also then than next previous last first second third fourth fifth final now soon later today yesterday tomorrow daily weekly monthly yearly annually morning noon midday afternoon evening night midnight anytime whenever wherever whoever whatever whichever howmany howmuch howlong howfar howoften howold whattime whatdate whatday whybecause",
})
DAILY_EMERGENCY_WORDS = frozenset(word for group in VOCABULARY_GROUPS.values() for word in group.split())
NLP_NAME = "Rule-based English NLP (tokenization, contraction expansion, dictionary lemmatization, synonym matching)"
CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are",
    "he's": "he is", "she's": "she is", "it's": "it is", "that's": "that is",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cannot": "can not", "won't": "will not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not",
    "i've": "i have", "we've": "we have", "they've": "they have",
    "i'll": "i will", "you'll": "you will", "we'll": "we will",
    "what's": "what is", "where's": "where is", "im": "i am",
    "wheres": "where is", "whats": "what is", "dont": "do not", "cant": "can not",
    "isnt": "is not", "arent": "are not", "ive": "i have", "youre": "you are",
    "doesnt": "does not", "didnt": "did not", "couldn't": "could not",
    "wouldn't": "would not", "shouldn't": "should not", "mustn't": "must not",
}
LEMMAS = {
    "drinking": "drink", "drinks": "drink", "drank": "drink", "drunk": "drink",
    "eating": "eat", "eats": "eat", "ate": "eat", "eaten": "eat",
    "walking": "walk", "walks": "walk", "walked": "walk",
    "calling": "call", "calls": "call", "called": "call",
    "helping": "help", "helps": "help", "helped": "help",
    "sleeping": "sleep", "sleeps": "sleep", "slept": "sleep",
    "sitting": "sit", "sits": "sit", "sat": "sit",
    "standing": "stand", "stands": "stand", "stood": "stand",
    "coming": "come", "comes": "come", "came": "come",
    "going": "go", "goes": "go", "went": "go", "gone": "go",
    "giving": "give", "gives": "give", "gave": "give", "given": "give",
    "taking": "take", "takes": "take", "took": "take", "taken": "take",
    "doctors": "doctor", "nurses": "nurse", "friends": "friend",
    "sisters": "sister", "brothers": "brother", "families": "family",
    "schools": "school", "hospitals": "hospital", "medicines": "medicine",
    "hurting": "hurt", "hurt": "hurt", "hurts": "hurt",
    "needing": "need", "needs": "need", "needed": "need",
    "wanting": "want", "wants": "want", "wanted": "want",
    "feeling": "feel", "feels": "feel", "felt": "feel",
    "looking": "look", "looks": "look", "looked": "look",
    "speaking": "speak", "speaks": "speak", "spoke": "speak",
    "understanding": "understand", "understood": "understand",
    "bleeds": "bleeding", "bled": "bleeding", "injuries": "injury",
    "burns": "burn", "burned": "burn", "burnt": "burn",
    "children": "child", "men": "man", "women": "woman",
}
PHRASES = {("thank", "you"): "thankyou", ("good", "morning"): "goodmorning",
           ("good", "night"): "goodnight", ("how", "are", "you"): "howareyou"}


def video_index(root):
    index = {}
    sources = video_sources(root)
    for directory in (Path(root) / "data" / "sign_videos",):
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            label = re.sub(r"[_\s-]+", " ", path.stem.casefold()).strip()
            if path.parent != directory:
                label = re.sub(r"[_\s-]+", " ", path.parent.name.casefold()).strip()
            if label == "thank you":
                label = "thankyou"
            if " " in label:
                continue
            if label not in DAILY_EMERGENCY_WORDS:
                continue
            record = sources.get(label, {})
            # These checks establish provenance/integrity, not linguistic certification.
            if record.get("source") != ISL_SOURCE or not record.get("url", "").startswith(ISL_SOURCE + "/resolve/"):
                continue
            expected_hash = record.get("sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                continue
            try:
                stat = path.stat()
                if not _integrity(str(path), expected_hash, stat.st_size, stat.st_mtime_ns):
                    continue
            except OSError:
                continue
            index.setdefault(label, path)
    return index


def sentence_steps(text, index):
    """Normalize English text without deleting negation, repeats or unknowns.

    This is a finite rule/dictionary pipeline, not a trained language model
    or a grammatical English-to-ISL translator. Each decision is reported.
    """
    raw = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[.!?;,:]", text.casefold().replace("’", "'"))
    words, clauses = [], []
    clause = 0
    for token in raw:
        if token in ".!?;,:":
            clause += 1
            continue
        for part in CONTRACTIONS.get(token, token).split():
            words.append(part)
            clauses.append(clause)
    steps = []
    phrases = {**PHRASES, **{tuple(label.split()): label for label in index if " " in label}}
    ordered_phrases = sorted(phrases.items(), key=lambda item: -len(item[0]))
    position = 0
    while position < len(words):
        word = words[position]
        phrase_label = None
        for phrase, target in ordered_phrases:
            if tuple(words[position:position + len(phrase)]) == phrase and clauses[position] == clauses[position + len(phrase) - 1] and (target in index or target == "thankyou"):
                word = " ".join(phrase)
                phrase_label = target
                position += len(phrase) - 1
                break
        base = word[:-2] if word.endswith("'s") else word
        lemma = word if word in index else LEMMAS.get(base, base)
        label = phrase_label or (word if word in index else ALIASES.get(lemma, lemma))
        reason = "phrase" if phrase_label else "exact" if word in index else "lemma + synonym" if lemma != word and label != lemma else "lemma" if lemma != word else "synonym" if label != word else "unmatched"
        steps.append({"word": word, "lemma": lemma, "label": label, "path": index.get(label), "method": reason, "clause": clauses[position]})
        position += 1
    return steps


def prepare_sign_sentence(text, index):
    """Remove limited English grammatical scaffolding for dictionary glossing.

    This is lexical preparation, not full ISL grammar/nonmanual generation.
    Unknown names, prepositions with spatial meaning and negation are retained.
    Past/perfect markers are explicit instead of being silently erased.
    """
    original = sentence_steps(text, index)
    if len(original) < 2:
        return {"steps": original, "omitted": []}
    steps, omitted = [], []
    pronouns = {"i", "you", "he", "she", "we", "they", "it"}
    participles = {"eaten", "drunk", "gone", "seen", "taken", "given", "done", "been", "made", "said", "felt", "found", "left", "lost", "bought", "brought", "written", "read", "met", "slept", "stood", "sat"}
    for position, step in enumerate(original):
        word = step["word"]
        following = original[position + 1] if position + 1 < len(original) and original[position + 1]["clause"] == step["clause"] else None
        clause = [entry for entry in original if entry["clause"] == step["clause"]]
        if word in {"a", "an", "the", "is", "am", "are"}:
            omitted.append(word)
            continue
        if word in {"do", "does"} and following and (following["label"] in pronouns or following["label"] == "not"):
            omitted.append(word)
            continue
        if word in {"was", "were", "did"}:
            explicit_past = any(entry["label"] in {"yesterday", "past", "before"} for entry in clause)
            auxiliary_did = word != "did" or (following and (following["label"] in pronouns or following["label"] == "not"))
            if auxiliary_did and (explicit_past or "past" in index):
                omitted.append(word)
                if not explicit_past:
                    steps.append({**step, "word": "past", "label": "past", "path": index["past"], "method": "explicit tense marker"})
                continue
        if word in {"has", "have", "had"} and following and following["word"] in participles:
            if "finish" in index:
                omitted.append(word)
                steps.append({**step, "word": "finish", "label": "finish", "path": index["finish"], "method": "completion marker"})
                continue
        steps.append(step)
    # Do not turn a message consisting only of grammar words into silent output.
    return {"steps": steps or original, "omitted": omitted if steps else []}
