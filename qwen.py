import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json

# 1. Configuration
model_name = "Qwen/Qwen2.5-7B-Instruct" 
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# 2. Diverse Topic List (Crucial for 300 hours of variety)
# 2. Diverse Topic List (Crucial for 300 hours of variety)
topics = [
    # Corporate / Office Life
    "working in an office and dealing with tight deadlines",
    "preparing slides for a pitch meeting or presentation",
    "complaining about toxic workplace culture and overtime",
    "applying for a new job, interviewing, and updating the CV",
    "doing performance reviews and negotiating salary",
    "remote work challenges, internet lag, and Zoom fatigue",
    "organizing a company team building trip or year-end party",
    "brainstorming marketing campaigns and analyzing KPIs",

    # Lifestyle & Social
    "ordering specialty coffee and reviewing a trendy new cafe",
    "planning a weekend getaway to Da Lat, checking in at homestays",
    "gossiping about dating apps, matching, and relationship red flags",
    "discussing work-life balance, burnout, and mental health",
    "shopping for streetwear, styling outfits, and hunting for sales",
    "adopting a pet, going to the vet, and buying pet food",
    "splitting the bill after a group dinner and using banking apps",

    # Tech & Gadgets
    "troubleshooting a broken laptop, lagging phone, or full storage",
    "reviewing the camera and battery life on the latest smartphone",
    "building a custom mechanical keyboard and buying switches",
    "complaining about slow Wi-Fi, resetting the router, or 4G data limits",
    "using AI tools, writing prompts, and automating daily tasks",
    "warning friends about online scams, phishing links, and hackers",
    "setting up a smart home system and connecting Bluetooth speakers",

    # Entertainment & Gaming
    "playing competitive games, ranking up, and team communication",
    "reviewing a new blockbuster movie, avoiding spoilers, and CGI",
    "discussing a viral TikTok trend, influencer drama, or cancel culture",
    "going to an EDM festival, VIP tickets, and the DJ lineup",
    "hunting for concert tickets online and the website crashing",
    "binge-watching a K-drama or Netflix series and discussing the plot",

    # Health, Fitness & Beauty
    "talking about football matches, gym routines, and personal records",
    "sharing an extensive skincare routine, serums, and sunscreen",
    "trying out a new diet, tracking macros, and clean eating",
    "booking a yoga, pilates, or boxing class via an app",
    "going to the clinic for a checkup, getting vitamins, and feeling sick",
    "booking a spa appointment for a massage and relaxation",

    # Daily Life & Errands
    "family dinner discussions about university majors and career paths",
    "booking a Grab or Be bike during rush hour and surge pricing",
    "hunting for apartment rentals, deposits, and dealing with landlords",
    "grocery shopping at the supermarket and comparing prices",
    "managing personal finance, tracking expenses, and credit card debt",
    "getting a driver's license, traffic jams, and motorbike maintenance"
]

def generate_vietlish_batch(topic, count=15):
    # The system prompt enforces Vietnamese as the base language
    system_msg = (
        "You are a native Vietnamese speaker who frequently uses English loanwords "
        "and phrases (Vietlish). Vietnamese is your primary language, but you switch "
        "to English for technical terms, feelings, or trendy slang."
    )
    
    user_msg = (
        f"Generate {count} natural chat sentences about {topic}. "
        "Rules: \n"
        "1. Vietnamese must be the main language.\n"
        "2. Mix in English naturally (e.g., 'mình có meeting', 'check out cái này', 'very chill').\n"
        "3. Use informal, southern or northern dialect patterns.\n"
        "Format: One sentence per line, no numbers."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            inputs.input_ids,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.85, # Higher temperature for more slang variety
            top_p=0.95
        )
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.split("assistant\n")[-1].strip()

# 3. Mass Generation Loop
output_file = "/scratch/midway3/khanhnd/asr_dev/vietlish_dataset.txt"

print(f"Starting generation. Target: ~300,000 sentences for 300 hours...")

with open(output_file, "w", encoding="utf-8") as f:
    for i in range(1000):  # Incremental loop
        current_topic = topics[i % len(topics)]
        batch = generate_vietlish_batch(current_topic)
        f.write(batch + "\n")
        print(batch)
        f.flush()
        if i % 5 == 0:
            print(f"Progress: Batch {i} saved.")