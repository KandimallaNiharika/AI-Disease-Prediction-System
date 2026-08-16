import streamlit as st
import pandas as pd
import joblib

# ============================================================
# LOAD MODEL AND DATA
# ============================================================

model = joblib.load("models/disease_model.pkl")

df = pd.read_csv("dataset/Training.csv")

if "Unnamed: 133" in df.columns:
    df = df.drop(columns=["Unnamed: 133"])

symptoms = list(df.drop(columns=["prognosis"]).columns)


# ============================================================
# DISEASE INFORMATION
# ============================================================

disease_info = {

"Fungal infection": {
    "telugu": "ఫంగస్ సంక్రమణ",
    "explanation": "A fungal infection is an infection caused by fungi, commonly affecting the skin.",
    "telugu_explanation": "ఫంగస్ సంక్రమణ అనేది ఫంగస్ వల్ల కలిగే సంక్రమణ. ఇది సాధారణంగా చర్మాన్ని ప్రభావితం చేస్తుంది.",
    "causes": "Warm and moist environments, excessive sweating, poor ventilation, or contact with infected people or objects.",
    "telugu_causes": "వేడి మరియు తేమ ఎక్కువగా ఉండే ప్రదేశాలు, అధికంగా చెమట పట్టడం లేదా సంక్రమిత వ్యక్తులు మరియు వస్తువులతో సంపర్కం వల్ల ఇది రావచ్చు.",
    "symptoms": "Itching, skin rash, redness and skin irritation.",
    "telugu_symptoms": "దురద, చర్మంపై దద్దుర్లు, ఎర్రబడటం మరియు చర్మం మంట."
},

"Allergy": {
    "telugu": "అలెర్జీ",
    "explanation": "An allergy is an immune system reaction to a substance that is usually harmless.",
    "telugu_explanation": "అలెర్జీ అనేది సాధారణంగా హాని చేయని పదార్థాలకు శరీర రోగనిరోధక వ్యవస్థ అతిగా స్పందించడం.",
    "causes": "Dust, pollen, certain foods, medicines, insect bites, or other allergens.",
    "telugu_causes": "దుమ్ము, పుప్పొడి, కొన్ని ఆహార పదార్థాలు, మందులు, పురుగుల కాటు లేదా ఇతర అలెర్జీ కారకాల వల్ల రావచ్చు.",
    "symptoms": "Sneezing, itching, skin rash, watery eyes and breathing difficulty.",
    "telugu_symptoms": "తుమ్ములు, దురద, చర్మంపై దద్దుర్లు, కళ్లలో నీరు మరియు శ్వాస తీసుకోవడంలో ఇబ్బంది."
},

"GERD": {
    "telugu": "గ్యాస్ట్రోఈసోఫేజియల్ రిఫ్లక్స్ వ్యాధి",
    "explanation": "GERD occurs when stomach acid frequently flows back into the food pipe.",
    "telugu_explanation": "కడుపులోని ఆమ్లం తరచుగా ఆహార నాళంలోకి తిరిగి రావడం వల్ల GERD వస్తుంది.",
    "causes": "Weakness of the lower esophageal muscle, obesity, large meals, or certain foods.",
    "telugu_causes": "ఆహార నాళం దిగువ కండరాల బలహీనత, అధిక బరువు, ఎక్కువగా తినడం లేదా కొన్ని ఆహార పదార్థాల వల్ల రావచ్చు.",
    "symptoms": "Heartburn, acidity, chest discomfort and regurgitation.",
    "telugu_symptoms": "గుండెల్లో మంట, ఆమ్లత్వం, ఛాతీలో అసౌకర్యం మరియు ఆహారం పైకి రావడం."
},

"Chronic cholestasis": {
    "telugu": "దీర్ఘకాలిక పిత్త ప్రవాహ అవరోధం",
    "explanation": "Chronic cholestasis occurs when bile flow from the liver is reduced or blocked for a long period.",
    "telugu_explanation": "కాలేయం నుండి పిత్తరసం ప్రవాహం ఎక్కువకాలం తగ్గడం లేదా అడ్డుపడడం వల్ల ఈ పరిస్థితి ఏర్పడుతుంది.",
    "causes": "Liver disease, bile duct disorders, certain medicines, or blockage of bile ducts.",
    "telugu_causes": "కాలేయ వ్యాధులు, పిత్త వాహిక సమస్యలు, కొన్ని మందులు లేదా పిత్త వాహికల్లో అడ్డంకుల వల్ల రావచ్చు.",
    "symptoms": "Jaundice, itching, dark urine and abdominal discomfort.",
    "telugu_symptoms": "కామెర్లు, దురద, ముదురు మూత్రం మరియు కడుపులో అసౌకర్యం."
},

"Drug Reaction": {
    "telugu": "మందుల ప్రతిచర్య",
    "explanation": "A drug reaction is an unwanted response of the body to a medicine.",
    "telugu_explanation": "మందుల ప్రతిచర్య అనేది ఒక మందుకు శరీరం చూపించే అవాంఛిత ప్రతిస్పందన.",
    "causes": "Sensitivity or allergy to a medicine, incorrect dosage, or side effects.",
    "telugu_causes": "మందుపై సున్నితత్వం లేదా అలెర్జీ, తప్పు మోతాదు లేదా మందుల దుష్ప్రభావాల వల్ల రావచ్చు.",
    "symptoms": "Skin rash, itching, fever, swelling or breathing difficulty.",
    "telugu_symptoms": "చర్మంపై దద్దుర్లు, దురద, జ్వరం, వాపు లేదా శ్వాస తీసుకోవడంలో ఇబ్బంది."
},

"Peptic ulcer diseae": {
    "telugu": "పెప్టిక్ పుండు",
    "explanation": "A peptic ulcer is an open sore that develops in the stomach or upper intestine.",
    "telugu_explanation": "కడుపు లేదా చిన్న ప్రేగు పైభాగంలో ఏర్పడే పుండును పెప్టిక్ పుండు అంటారు.",
    "causes": "H. pylori infection, long-term use of certain pain medicines, smoking or alcohol.",
    "telugu_causes": "H. pylori సంక్రమణ, కొన్ని నొప్పి నివారణ మందులను ఎక్కువకాలం వాడటం, ధూమపానం లేదా మద్యం వల్ల రావచ్చు.",
    "symptoms": "Stomach pain, indigestion, nausea and sometimes stomach bleeding.",
    "telugu_symptoms": "కడుపునొప్పి, అజీర్ణం, వికారం మరియు కొన్నిసార్లు కడుపులో రక్తస్రావం."
},

"AIDS": {
    "telugu": "ఎయిడ్స్",
    "explanation": "AIDS is an advanced stage of HIV infection that weakens the immune system.",
    "telugu_explanation": "ఎయిడ్స్ అనేది HIV సంక్రమణ యొక్క తీవ్రమైన దశ. ఇది శరీర రోగనిరోధక వ్యవస్థను బలహీనపరుస్తుంది.",
    "causes": "It is caused by HIV infection.",
    "telugu_causes": "HIV వైరస్ సంక్రమణ వల్ల ఎయిడ్స్ ఏర్పడుతుంది.",
    "symptoms": "Weakness, weight loss, recurrent infections and fever.",
    "telugu_symptoms": "బలహీనత, బరువు తగ్గడం, తరచుగా సంక్రమణలు మరియు జ్వరం."
},

"Diabetes ": {
    "telugu": "మధుమేహం",
    "explanation": "Diabetes is a condition in which blood sugar levels remain higher than normal.",
    "telugu_explanation": "రక్తంలో చక్కెర స్థాయి సాధారణం కంటే ఎక్కువగా ఉండే పరిస్థితిని మధుమేహం అంటారు.",
    "causes": "Insufficient insulin production, insulin resistance, genetics and lifestyle factors.",
    "telugu_causes": "ఇన్సులిన్ తగినంతగా ఉత్పత్తి కాకపోవడం, ఇన్సులిన్ నిరోధకత, జన్యుపరమైన కారణాలు మరియు జీవనశైలి కారణాలు.",
    "symptoms": "Excessive thirst, frequent urination, increased hunger and weight changes.",
    "telugu_symptoms": "అధిక దాహం, తరచుగా మూత్రవిసర్జన, ఎక్కువ ఆకలి మరియు బరువులో మార్పులు."
},

"Gastroenteritis": {
    "telugu": "కడుపు మరియు ప్రేగుల వాపు",
    "explanation": "Gastroenteritis is inflammation of the stomach and intestines.",
    "telugu_explanation": "కడుపు మరియు ప్రేగుల్లో వాపు ఏర్పడే పరిస్థితిని గ్యాస్ట్రోఎంటరైటిస్ అంటారు.",
    "causes": "Viruses, bacteria, contaminated food or water.",
    "telugu_causes": "వైరస్లు, బ్యాక్టీరియా, కలుషిత ఆహారం లేదా నీటి వల్ల రావచ్చు.",
    "symptoms": "Diarrhea, vomiting, abdominal pain, nausea and fever.",
    "telugu_symptoms": "విరేచనాలు, వాంతులు, కడుపునొప్పి, వికారం మరియు జ్వరం."
},

"Bronchial Asthma": {
    "telugu": "శ్వాసనాళాల ఆస్తమా",
    "explanation": "Asthma is a condition in which the airways become inflamed and narrow.",
    "telugu_explanation": "శ్వాసనాళాల్లో వాపు మరియు సంకోచం ఏర్పడే పరిస్థితిని ఆస్తమా అంటారు.",
    "causes": "Allergens, air pollution, respiratory infections, exercise or family history.",
    "telugu_causes": "అలెర్జీలు, వాయు కాలుష్యం, శ్వాసకోశ సంక్రమణలు, వ్యాయామం లేదా కుటుంబ చరిత్ర వల్ల ప్రభావితం కావచ్చు.",
    "symptoms": "Breathlessness, coughing, wheezing and chest tightness.",
    "telugu_symptoms": "శ్వాస తీసుకోవడంలో ఇబ్బంది, దగ్గు, శ్వాసలో శబ్దం మరియు ఛాతీ బిగుతు."
},

"Hypertension ": {
    "telugu": "అధిక రక్తపోటు",
    "explanation": "Hypertension means blood pressure remains consistently higher than normal.",
    "telugu_explanation": "రక్తపోటు నిరంతరం సాధారణ స్థాయి కంటే ఎక్కువగా ఉండే పరిస్థితిని అధిక రక్తపోటు అంటారు.",
    "causes": "Genetics, high salt intake, obesity, stress, inactivity and other conditions.",
    "telugu_causes": "జన్యుపరమైన కారణాలు, అధిక ఉప్పు తీసుకోవడం, అధిక బరువు, ఒత్తిడి మరియు శారీరక శ్రమ లేకపోవడం వంటి కారణాలు ప్రభావితం చేయవచ్చు.",
    "symptoms": "It may have no symptoms, but some people experience headache or dizziness.",
    "telugu_symptoms": "చాలా సందర్భాల్లో లక్షణాలు ఉండకపోవచ్చు. కొందరికి తలనొప్పి లేదా తలతిరుగుడు ఉండవచ్చు."
},

"Migraine": {
    "telugu": "పార్శ్వపు తలనొప్పి",
    "explanation": "Migraine is a neurological condition that can cause repeated moderate to severe headaches.",
    "telugu_explanation": "మైగ్రేన్ అనేది తరచుగా తీవ్రమైన తలనొప్పిని కలిగించే నాడీ సంబంధిత పరిస్థితి.",
    "causes": "Genetics, hormonal changes, stress, lack of sleep and certain foods can trigger it.",
    "telugu_causes": "జన్యుపరమైన కారణాలు, హార్మోన్ల మార్పులు, ఒత్తిడి, నిద్రలేమి మరియు కొన్ని ఆహారాలు కారణాలను ప్రేరేపించవచ్చు.",
    "symptoms": "Severe headache, nausea, sensitivity to light and visual disturbances.",
    "telugu_symptoms": "తీవ్రమైన తలనొప్పి, వికారం, కాంతిని తట్టుకోలేకపోవడం మరియు దృష్టిలో మార్పులు."
},

"Jaundice": {
    "telugu": "కామెర్లు",
    "explanation": "Jaundice causes yellowing of the skin and eyes due to increased bilirubin in the blood.",
    "telugu_explanation": "రక్తంలో బిలిరుబిన్ పెరగడం వల్ల చర్మం మరియు కళ్లలో పసుపు రంగు కనిపించే పరిస్థితిని కామెర్లు అంటారు.",
    "causes": "Liver disease, bile duct blockage, certain blood disorders or infections.",
    "telugu_causes": "కాలేయ వ్యాధులు, పిత్త వాహికల్లో అడ్డంకులు, కొన్ని రక్త సంబంధిత సమస్యలు లేదా సంక్రమణల వల్ల రావచ్చు.",
    "symptoms": "Yellow skin, yellow eyes, dark urine, nausea and loss of appetite.",
    "telugu_symptoms": "చర్మం పసుపు రంగులోకి మారడం, కళ్లలో పసుపు రంగు, ముదురు మూత్రం, వికారం మరియు ఆకలి తగ్గడం."
},

"Malaria": {
    "telugu": "మలేరియా",
    "explanation": "Malaria is an infectious disease caused by parasites transmitted through infected mosquitoes.",
    "telugu_explanation": "సంక్రమిత దోమల ద్వారా వ్యాపించే పరాన్నజీవుల వల్ల మలేరియా వస్తుంది.",
    "causes": "Infection with malaria parasites transmitted by infected Anopheles mosquitoes.",
    "telugu_causes": "సంక్రమిత ఆడ అనోఫిలిస్ దోమ కాటు ద్వారా మలేరియా పరాన్నజీవులు శరీరంలోకి ప్రవేశించడం వల్ల వస్తుంది.",
    "symptoms": "Fever, chills, sweating, headache and weakness.",
    "telugu_symptoms": "జ్వరం, చలి, చెమటలు, తలనొప్పి మరియు బలహీనత."
},

"Chicken pox": {
    "telugu": "ఆటలమ్మ",
    "explanation": "Chickenpox is a contagious viral infection that causes an itchy rash.",
    "telugu_explanation": "ఆటలమ్మ అనేది దురదతో కూడిన దద్దుర్లను కలిగించే అంటువ్యాధి.",
    "causes": "It is caused by the varicella-zoster virus and spreads through close contact.",
    "telugu_causes": "వరిసెల్లా-జోస్టర్ వైరస్ వల్ల వస్తుంది మరియు సన్నిహిత సంపర్కం ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Fever, tiredness and itchy fluid-filled skin blisters.",
    "telugu_symptoms": "జ్వరం, అలసట మరియు ద్రవంతో నిండిన దురద కలిగించే చర్మపు పొక్కులు."
},

"Dengue": {
    "telugu": "డెంగ్యూ వ్యాధి",
    "explanation": "Dengue is a viral infection transmitted mainly by infected Aedes mosquitoes.",
    "telugu_explanation": "సంక్రమిత ఏడిస్ దోమల ద్వారా వ్యాపించే వైరల్ వ్యాధిని డెంగ్యూ అంటారు.",
    "causes": "Infection with dengue virus transmitted by infected mosquitoes.",
    "telugu_causes": "సంక్రమిత ఏడిస్ దోమ కాటు ద్వారా డెంగ్యూ వైరస్ శరీరంలోకి ప్రవేశించడం వల్ల వస్తుంది.",
    "symptoms": "High fever, headache, pain behind the eyes, muscle pain and rash.",
    "telugu_symptoms": "అధిక జ్వరం, తలనొప్పి, కళ్ల వెనుక నొప్పి, కండరాల నొప్పి మరియు దద్దుర్లు."
},

"Typhoid": {
    "telugu": "టైఫాయిడ్ జ్వరం",
    "explanation": "Typhoid fever is a bacterial infection that can affect the digestive system and bloodstream.",
    "telugu_explanation": "టైఫాయిడ్ అనేది జీర్ణవ్యవస్థ మరియు రక్తప్రవాహాన్ని ప్రభావితం చేసే బ్యాక్టీరియా సంక్రమణ.",
    "causes": "It is caused by Salmonella Typhi and commonly spreads through contaminated food or water.",
    "telugu_causes": "సాల్మొనెల్లా టైఫి బ్యాక్టీరియా వల్ల వస్తుంది. కలుషిత ఆహారం లేదా నీటి ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Persistent fever, weakness, stomach pain, headache and diarrhea or constipation.",
    "telugu_symptoms": "తీవ్రమైన జ్వరం, బలహీనత, కడుపునొప్పి, తలనొప్పి మరియు విరేచనాలు లేదా మలబద్ధకం."
},

"hepatitis A": {
    "telugu": "హెపటైటిస్ A",
    "explanation": "Hepatitis A is a viral infection that causes inflammation of the liver.",
    "telugu_explanation": "హెపటైటిస్ A కాలేయంలో వాపును కలిగించే వైరల్ సంక్రమణ.",
    "causes": "Usually spreads through contaminated food or water.",
    "telugu_causes": "సాధారణంగా కలుషిత ఆహారం లేదా నీటి ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Fatigue, nausea, abdominal pain, dark urine and jaundice.",
    "telugu_symptoms": "అలసట, వికారం, కడుపునొప్పి, ముదురు మూత్రం మరియు కామెర్లు."
},

"Hepatitis B": {
    "telugu": "హెపటైటిస్ B",
    "explanation": "Hepatitis B is a viral infection that affects the liver.",
    "telugu_explanation": "హెపటైటిస్ B కాలేయాన్ని ప్రభావితం చేసే వైరల్ సంక్రమణ.",
    "causes": "It spreads through infected blood and certain body fluids.",
    "telugu_causes": "సంక్రమిత రక్తం మరియు కొన్ని శరీర ద్రవాల ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Fatigue, nausea, abdominal discomfort, dark urine and jaundice.",
    "telugu_symptoms": "అలసట, వికారం, కడుపులో అసౌకర్యం, ముదురు మూత్రం మరియు కామెర్లు."
},

"Hepatitis C": {
    "telugu": "హెపటైటిస్ C",
    "explanation": "Hepatitis C is a viral infection that can cause liver inflammation and long-term liver disease.",
    "telugu_explanation": "హెపటైటిస్ C కాలేయంలో వాపును కలిగించే వైరల్ సంక్రమణ. ఇది దీర్ఘకాలిక కాలేయ వ్యాధికి దారితీయవచ్చు.",
    "causes": "It is mainly spread through contact with infected blood.",
    "telugu_causes": "ప్రధానంగా సంక్రమిత రక్తంతో సంపర్కం ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Fatigue, nausea, abdominal pain and sometimes jaundice.",
    "telugu_symptoms": "అలసట, వికారం, కడుపునొప్పి మరియు కొన్నిసార్లు కామెర్లు."
},

"Hepatitis D": {
    "telugu": "హెపటైటిస్ D",
    "explanation": "Hepatitis D is a viral liver infection that occurs only in people who have hepatitis B infection.",
    "telugu_explanation": "హెపటైటిస్ D అనేది హెపటైటిస్ B ఉన్నవారిలో మాత్రమే వచ్చే వైరల్ కాలేయ సంక్రమణ.",
    "causes": "It is caused by hepatitis D virus and requires hepatitis B infection.",
    "telugu_causes": "హెపటైటిస్ D వైరస్ వల్ల వస్తుంది మరియు హెపటైటిస్ B సంక్రమణ అవసరం.",
    "symptoms": "Fatigue, nausea, abdominal pain and jaundice.",
    "telugu_symptoms": "అలసట, వికారం, కడుపునొప్పి మరియు కామెర్లు."
},

"Hepatitis E": {
    "telugu": "హెపటైటిస్ E",
    "explanation": "Hepatitis E is a viral infection that causes inflammation of the liver.",
    "telugu_explanation": "హెపటైటిస్ E కాలేయంలో వాపును కలిగించే వైరల్ సంక్రమణ.",
    "causes": "It commonly spreads through contaminated water or food.",
    "telugu_causes": "సాధారణంగా కలుషిత నీరు లేదా ఆహారం ద్వారా వ్యాపిస్తుంది.",
    "symptoms": "Fatigue, nausea, abdominal pain, dark urine and jaundice.",
    "telugu_symptoms": "అలసట, వికారం, కడుపునొప్పి, ముదురు మూత్రం మరియు కామెర్లు."
},

"Alcoholic hepatitis": {
    "telugu": "మద్యపానం వల్ల కలిగే కాలేయ వాపు",
    "explanation": "Alcoholic hepatitis is inflammation of the liver associated with heavy alcohol use.",
    "telugu_explanation": "అధికంగా మద్యం సేవించడం వల్ల కాలేయంలో వాపు ఏర్పడే పరిస్థితిని ఆల్కహాలిక్ హెపటైటిస్ అంటారు.",
    "causes": "Long-term or heavy alcohol consumption.",
    "telugu_causes": "దీర్ఘకాలం లేదా అధికంగా మద్యం సేవించడం వల్ల వస్తుంది.",
    "symptoms": "Abdominal pain, loss of appetite, jaundice, nausea and weakness.",
    "telugu_symptoms": "కడుపునొప్పి, ఆకలి తగ్గడం, కామెర్లు, వికారం మరియు బలహీనత."
},

"Tuberculosis": {
    "telugu": "క్షయ వ్యాధి",
    "explanation": "Tuberculosis is an infectious disease caused by Mycobacterium tuberculosis, commonly affecting the lungs.",
    "telugu_explanation": "మైకోబ్యాక్టీరియం ట్యూబర్‌క్యులోసిస్ అనే బ్యాక్టీరియా వల్ల కలిగే అంటువ్యాధిని క్షయ వ్యాధి అంటారు.",
    "causes": "It spreads through the air when an infected person coughs or sneezes.",
    "telugu_causes": "సంక్రమిత వ్యక్తి దగ్గినప్పుడు లేదా తుమ్మినప్పుడు గాలిలో వ్యాపించే సూక్ష్మక్రిముల ద్వారా సంక్రమించవచ్చు.",
    "symptoms": "Persistent cough, fever, weight loss, weakness and sometimes blood in sputum.",
    "telugu_symptoms": "దీర్ఘకాలిక దగ్గు, జ్వరం, బరువు తగ్గడం, బలహీనత మరియు కొన్నిసార్లు కఫంలో రక్తం."
},

"Common Cold": {
    "telugu": "సాధారణ జలుబు",
    "explanation": "The common cold is a mild viral infection affecting the nose and throat.",
    "telugu_explanation": "ముక్కు మరియు గొంతును ప్రభావితం చేసే తేలికపాటి వైరల్ సంక్రమణను సాధారణ జలుబు అంటారు.",
    "causes": "Many different respiratory viruses can cause it.",
    "telugu_causes": "వివిధ రకాల శ్వాసకోశ వైరస్ల వల్ల సాధారణ జలుబు రావచ్చు.",
    "symptoms": "Runny nose, sneezing, cough, congestion and sore throat.",
    "telugu_symptoms": "ముక్కు కారడం, తుమ్ములు, దగ్గు, ముక్కు దిబ్బడ మరియు గొంతు నొప్పి."
},

"Pneumonia": {
    "telugu": "న్యూమోనియా",
    "explanation": "Pneumonia is an infection that causes inflammation in the air sacs of the lungs.",
    "telugu_explanation": "ఊపిరితిత్తుల్లోని గాలి సంచుల్లో వాపు కలిగించే సంక్రమణను న్యూమోనియా అంటారు.",
    "causes": "Bacteria, viruses or fungi can cause pneumonia.",
    "telugu_causes": "బ్యాక్టీరియా, వైరస్లు లేదా ఫంగస్ వల్ల న్యూమోనియా రావచ్చు.",
    "symptoms": "Cough, fever, chest pain, breathlessness and weakness.",
    "telugu_symptoms": "దగ్గు, జ్వరం, ఛాతీ నొప్పి, శ్వాస తీసుకోవడంలో ఇబ్బంది మరియు బలహీనత."
},

"Dimorphic hemmorhoids(piles)": {
    "telugu": "పైల్స్ / మూలవ్యాధి",
    "explanation": "Hemorrhoids are swollen veins around the anus or lower rectum.",
    "telugu_explanation": "మలద్వారం చుట్టూ లేదా దిగువ మలాశయంలోని సిరలు వాపుకు గురయ్యే పరిస్థితిని పైల్స్ అంటారు.",
    "causes": "Constipation, straining during bowel movements, pregnancy or prolonged sitting.",
    "telugu_causes": "మలబద్ధకం, మలవిసర్జన సమయంలో ఎక్కువ ఒత్తిడి పెట్టడం, గర్భధారణ లేదా ఎక్కువసేపు కూర్చోవడం వల్ల రావచ్చు.",
    "symptoms": "Pain, itching, swelling or bleeding during bowel movements.",
    "telugu_symptoms": "నొప్పి, దురద, వాపు లేదా మలవిసర్జన సమయంలో రక్తస్రావం."
},

"Heart attack": {
    "telugu": "గుండెపోటు",
    "explanation": "A heart attack occurs when blood flow to part of the heart muscle becomes blocked.",
    "telugu_explanation": "గుండె కండరాలకు రక్తప్రసరణ అడ్డుపడినప్పుడు గుండెపోటు సంభవిస్తుంది.",
    "causes": "Usually caused by blockage of a coronary artery due to plaque or a blood clot.",
    "telugu_causes": "సాధారణంగా గుండె రక్తనాళాల్లో కొవ్వు పేరుకుపోవడం లేదా రక్తం గడ్డకట్టడం వల్ల రక్తప్రసరణ అడ్డుపడుతుంది.",
    "symptoms": "Chest pain or pressure, sweating, breathlessness, nausea or pain spreading to the arm or jaw.",
    "telugu_symptoms": "ఛాతీలో నొప్పి లేదా బిగుతు, చెమటలు, శ్వాస తీసుకోవడంలో ఇబ్బంది, వికారం లేదా చేతి/దవడకు వ్యాపించే నొప్పి."
},

"Varicose veins": {
    "telugu": "వెరికోస్ సిరలు",
    "explanation": "Varicose veins are enlarged and twisted veins, usually in the legs.",
    "telugu_explanation": "సాధారణంగా కాళ్లలో సిరలు ఉబ్బి మెలికలు తిరిగినట్లుగా కనిపించే పరిస్థితిని వెరికోస్ సిరలు అంటారు.",
    "causes": "Weak vein valves, prolonged standing, age, pregnancy or family history.",
    "telugu_causes": "సిరల వాల్వ్‌ల బలహీనత, ఎక్కువసేపు నిలబడటం, వయస్సు, గర్భధారణ లేదా కుటుంబ చరిత్ర వల్ల రావచ్చు.",
    "symptoms": "Visible veins, leg pain, swelling and heaviness.",
    "telugu_symptoms": "సిరలు స్పష్టంగా కనిపించడం, కాళ్ల నొప్పి, వాపు మరియు బరువుగా అనిపించడం."
},

"Hypothyroidism": {
    "telugu": "థైరాయిడ్ హార్మోన్ల లోపం",
    "explanation": "Hypothyroidism occurs when the thyroid gland does not produce enough thyroid hormones.",
    "telugu_explanation": "థైరాయిడ్ గ్రంథి తగినంత హార్మోన్లను ఉత్పత్తి చేయనప్పుడు హైపోథైరాయిడిజం వస్తుంది.",
    "causes": "Autoimmune disease, thyroid treatment, certain medicines or iodine problems.",
    "telugu_causes": "ఆటో ఇమ్యూన్ వ్యాధులు, థైరాయిడ్ చికిత్సలు, కొన్ని మందులు లేదా అయోడిన్ సమస్యల వల్ల రావచ్చు.",
    "symptoms": "Fatigue, weight gain, cold sensitivity, dry skin and slow heart rate.",
    "telugu_symptoms": "అలసట, బరువు పెరగడం, చలిని ఎక్కువగా అనుభవించడం, పొడి చర్మం మరియు గుండె స్పందన నెమ్మదించడం."
},

"Hyperthyroidism": {
    "telugu": "థైరాయిడ్ హార్మోన్ల అధిక స్థాయి",
    "explanation": "Hyperthyroidism occurs when the thyroid gland produces too much thyroid hormone.",
    "telugu_explanation": "థైరాయిడ్ గ్రంథి అధికంగా హార్మోన్లను ఉత్పత్తి చేసినప్పుడు హైపర్‌థైరాయిడిజం వస్తుంది.",
    "causes": "Graves disease, thyroid nodules or thyroid inflammation.",
    "telugu_causes": "గ్రేవ్స్ వ్యాధి, థైరాయిడ్ నోడ్యూల్స్ లేదా థైరాయిడ్ వాపు వల్ల రావచ్చు.",
    "symptoms": "Weight loss, fast heartbeat, sweating, anxiety and increased appetite.",
    "telugu_symptoms": "బరువు తగ్గడం, గుండె వేగంగా కొట్టుకోవడం, చెమటలు, ఆందోళన మరియు ఆకలి పెరగడం."
},

"Hypoglycemia": {
    "telugu": "రక్తంలో చక్కెర తగ్గడం",
    "explanation": "Hypoglycemia occurs when blood glucose levels become lower than normal.",
    "telugu_explanation": "రక్తంలో గ్లూకోజ్ స్థాయి సాధారణం కంటే తక్కువగా ఉన్నప్పుడు హైపోగ్లైసీమియా అంటారు.",
    "causes": "Diabetes medicines, skipping meals, excessive exercise or alcohol.",
    "telugu_causes": "మధుమేహ మందులు, భోజనం మానేయడం, అధిక వ్యాయామం లేదా మద్యం వల్ల రావచ్చు.",
    "symptoms": "Sweating, shaking, hunger, dizziness, confusion and weakness.",
    "telugu_symptoms": "చెమటలు, వణుకు, ఆకలి, తలతిరుగుడు, గందరగోళం మరియు బలహీనత."
},

"Osteoarthristis": {
    "telugu": "కీళ్ల అరుగుదల వ్యాధి",
    "explanation": "Osteoarthritis is a condition in which the protective cartilage in joints gradually wears down.",
    "telugu_explanation": "కీళ్లను రక్షించే మృదులాస్థి క్రమంగా అరిగిపోవడం వల్ల ఆస్టియోఆర్థరైటిస్ వస్తుంది.",
    "causes": "Age, joint injury, obesity and repeated stress on joints.",
    "telugu_causes": "వయస్సు, కీళ్ల గాయం, అధిక బరువు మరియు కీళ్లపై పదేపదే ఒత్తిడి వల్ల రావచ్చు.",
    "symptoms": "Joint pain, stiffness, swelling and difficulty moving.",
    "telugu_symptoms": "కీళ్ల నొప్పి, బిగుతు, వాపు మరియు కదలడంలో ఇబ్బంది."
},

"Arthritis": {
    "telugu": "కీళ్ల వాపు",
    "explanation": "Arthritis refers to conditions that cause inflammation and problems in the joints.",
    "telugu_explanation": "కీళ్లలో వాపు మరియు ఇతర సమస్యలను కలిగించే పరిస్థితులను ఆర్థరైటిస్ అంటారు.",
    "causes": "Autoimmune conditions, joint wear, infections or other inflammatory conditions.",
    "telugu_causes": "ఆటో ఇమ్యూన్ సమస్యలు, కీళ్ల అరుగుదల, సంక్రమణలు లేదా ఇతర వాపు సంబంధిత పరిస్థితుల వల్ల రావచ్చు.",
    "symptoms": "Joint pain, swelling, stiffness and reduced movement.",
    "telugu_symptoms": "కీళ్ల నొప్పి, వాపు, బిగుతు మరియు కదలిక తగ్గడం."
},

"(vertigo) Paroymsal  Positional Vertigo": {
    "telugu": "స్థాన మార్పు వల్ల కలిగే తలతిరుగుడు",
    "explanation": "BPPV is a common inner-ear condition that causes brief episodes of dizziness with certain head movements.",
    "telugu_explanation": "తలను కొన్ని విధాలుగా కదిలించినప్పుడు కొద్దిసేపు తలతిరుగుడు కలిగించే లోపలి చెవి సమస్యను BPPV అంటారు.",
    "causes": "Small crystals becoming displaced in the inner ear.",
    "telugu_causes": "లోపలి చెవిలోని చిన్న స్ఫటికాలు తమ స్థానంలో నుంచి కదలడం వల్ల సాధారణంగా ఏర్పడుతుంది.",
    "symptoms": "Spinning sensation, dizziness, loss of balance and nausea.",
    "telugu_symptoms": "చుట్టూ తిరుగుతున్నట్లు అనిపించడం, తలతిరుగుడు, సమతుల్యత కోల్పోవడం మరియు వికారం."
},

"Acne": {
    "telugu": "మొటిమలు",
    "explanation": "Acne is a common skin condition caused by blocked hair follicles and increased oil production.",
    "telugu_explanation": "చర్మంలోని రోమ కూపాలు మూసుకుపోవడం మరియు అధికంగా నూనె ఉత్పత్తి కావడం వల్ల మొటిమలు ఏర్పడతాయి.",
    "causes": "Hormonal changes, excess oil, bacteria and blocked pores.",
    "telugu_causes": "హార్మోన్ల మార్పులు, అధిక చర్మ నూనె, బ్యాక్టీరియా మరియు మూసుకుపోయిన రంధ్రాల వల్ల రావచ్చు.",
    "symptoms": "Pimples, blackheads, whiteheads and inflamed skin.",
    "telugu_symptoms": "మొటిమలు, బ్లాక్‌హెడ్స్, వైట్‌హెడ్స్ మరియు చర్మంలో వాపు."
},

"Urinary tract infection": {
    "telugu": "మూత్ర మార్గ సంక్రమణ",
    "explanation": "A urinary tract infection is an infection affecting the urinary system.",
    "telugu_explanation": "మూత్ర వ్యవస్థలో ఏర్పడే సంక్రమణను మూత్ర మార్గ సంక్రమణ అంటారు.",
    "causes": "Usually caused by bacteria entering the urinary tract.",
    "telugu_causes": "సాధారణంగా బ్యాక్టీరియా మూత్ర మార్గంలోకి ప్రవేశించడం వల్ల వస్తుంది.",
    "symptoms": "Burning urination, frequent urination, abdominal discomfort and foul-smelling urine.",
    "telugu_symptoms": "మూత్ర విసర్జన సమయంలో మంట, తరచుగా మూత్రం రావడం, కడుపులో అసౌకర్యం మరియు దుర్వాసనతో కూడిన మూత్రం."
},

"Psoriasis": {
    "telugu": "చర్మపు పొలుసుల వ్యాధి",
    "explanation": "Psoriasis is a chronic condition in which skin cells build up rapidly, causing thick patches.",
    "telugu_explanation": "చర్మ కణాలు వేగంగా పెరగడం వల్ల మందమైన పొలుసులతో కూడిన చర్మపు మచ్చలు ఏర్పడే దీర్ఘకాలిక పరిస్థితిని సోరియాసిస్ అంటారు.",
    "causes": "Immune system problems, genetics and environmental triggers.",
    "telugu_causes": "రోగనిరోధక వ్యవస్థలో మార్పులు, జన్యుపరమైన కారణాలు మరియు పర్యావరణ కారణాలు ప్రభావితం చేయవచ్చు.",
    "symptoms": "Red patches, dry skin, scaling and itching.",
    "telugu_symptoms": "ఎర్రటి మచ్చలు, పొడి చర్మం, పొలుసులు మరియు దురద."
},

"Impetigo": {
    "telugu": "చర్మంపై ఏర్పడే బ్యాక్టీరియా సంక్రమణ",
    "explanation": "Impetigo is a contagious bacterial infection of the skin that commonly causes sores and crusts.",
    "telugu_explanation": "చర్మంపై పుండ్లు మరియు పొరలు ఏర్పడే అంటువ్యాధి బ్యాక్టీరియా సంక్రమణను ఇంపెటిగో అంటారు.",
    "causes": "Usually caused by Staphylococcus or Streptococcus bacteria entering broken skin.",
    "telugu_causes": "స్టాఫిలోకోకస్ లేదా స్ట్రెప్టోకోకస్ బ్యాక్టీరియా చర్మంలోని చిన్న గాయాల ద్వారా ప్రవేశించడం వల్ల రావచ్చు.",
    "symptoms": "Red sores, blisters, itching and yellowish crusts.",
    "telugu_symptoms": "ఎర్రటి పుండ్లు, పొక్కులు, దురద మరియు పసుపు రంగు పొరలు."
}

}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🩺",
    layout="centered"
)


# ============================================================
# TITLE
# ============================================================

st.title("🩺 AI Disease Prediction System")

st.write(
    "Select the symptoms you are experiencing to find "
    "possible diseases and learn about them."
)

st.warning(
    "⚠️ Educational purpose only. This system does not provide "
    "a medical diagnosis. Please consult a qualified healthcare professional."
)


# ============================================================
# LANGUAGE
# ============================================================

language = st.selectbox(
    "🌐 Choose Language",
    ["English", "Telugu"]
)


# ============================================================
# SYMPTOMS
# ============================================================

selected_symptoms = st.multiselect(
    "🩺 Select your symptoms:",
    symptoms,
    format_func=lambda x: x.replace("_", " ")
)


# ============================================================
# PREDICTION BUTTON
# ============================================================

if st.button("🔍 Find Possible Diseases"):

    if len(selected_symptoms) == 0:

        st.error("Please select at least one symptom.")

    else:

        # Create model input
        input_data = [0] * len(symptoms)

        for symptom in selected_symptoms:

            index = symptoms.index(symptom)
            input_data[index] = 1

        input_df = pd.DataFrame(
            [input_data],
            columns=symptoms
        )

        # Get model scores
        probabilities = model.predict_proba(input_df)[0]

        diseases = model.classes_

        results = pd.DataFrame({
            "Disease": diseases,
            "Probability": probabilities
        })

        results = results.sort_values(
            by="Probability",
            ascending=False
        )

        # Top 3 possibilities
        top_results = results.head(3)

        st.subheader("🔍 Possible Diseases")

        st.info(
            "These are possible matches based on the selected symptoms. "
            "They are not a confirmed medical diagnosis."
        )

        for position, (_, row) in enumerate(
            top_results.iterrows(),
            start=1
        ):

            disease = row["Disease"]

            score = row["Probability"] * 100

            info = disease_info.get(disease)


            # ====================================================
            # DISEASE NAME
            # ====================================================

            if info:

                telugu_name = info["telugu"]

            else:

                telugu_name = disease


            if language == "Telugu":

                st.subheader(
                    f"{position}. {disease} ({telugu_name})"
                )

            else:

                st.subheader(
                    f"{position}. {disease}"
                )


            st.write(
                f"**Model score: {score:.2f}%**"
            )

            st.progress(
                float(row["Probability"])
            )


            # ====================================================
            # EXPLANATION
            # ====================================================

            if info:

                if language == "Telugu":

                    st.markdown("### 📖 వ్యాధి గురించి")

                    st.write(
                        info["telugu_explanation"]
                    )

                    st.markdown("### ❓ ఎందుకు వస్తుంది?")

                    st.write(
                        info["telugu_causes"]
                    )

                    st.markdown("### 🩺 సాధారణ లక్షణాలు")

                    st.write(
                        info["telugu_symptoms"]
                    )

                else:

                    st.markdown("### 📖 What is this disease?")

                    st.write(
                        info["explanation"]
                    )

                    st.markdown("### ❓ Why can it occur?")

                    st.write(
                        info["causes"]
                    )

                    st.markdown("### 🩺 Common symptoms")

                    st.write(
                        info["symptoms"]
                    )

            else:

                st.write(
                    "Detailed information is not available for this disease."
                )

            st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "AI Disease Prediction System | Educational Project"
)
