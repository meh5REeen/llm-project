"""Original paired evaluation items. Keep each pair together in statistical analysis."""
import json
from pathlib import Path

QA = """A shop has 36 pens and sells a quarter. How many remain?|27|ایک دکان میں 36 قلم ہیں۔ ایک چوتھائی فروخت ہو گئے۔ کتنے باقی ہیں؟|27
Which planet is closest to the Sun?|Mercury|سورج کے سب سے قریب کون سا سیارہ ہے؟|عطارد
A train leaves at 09:25 and travels for 50 minutes. When does it arrive?|10:15|ٹرین صبح 9 بج کر 25 منٹ پر روانہ ہوئی۔ سفر 50 منٹ کا تھا۔ وہ کب پہنچی؟|صبح 10 بج کر 15 منٹ
Why does a metal spoon in hot soup get warm? Answer in one sentence.|Heat passes through the metal by conduction.|گرم سوپ میں دھات کا چمچ کیوں گرم ہو جاتا ہے؟ ایک جملے میں جواب دیں۔|دھات میں حرارت ترسیل کے ذریعے پھیلتی ہے۔
Name the river that flows through Sukkur.|Indus|سکھر سے گزرنے والے دریا کا نام بتائیں۔|دریائے سندھ
Nida arrived before Omar but after Sara. Who arrived first?|Sara|ندا عمر سے پہلے لیکن سارہ کے بعد پہنچی۔ سب سے پہلے کون پہنچا؟|سارہ
What is the opposite of temporary? Give one word.|Permanent|عارضی کا متضاد ایک لفظ میں بتائیں۔|مستقل
A square garden has sides of 7 metres. What is its area?|49 square metres|ایک مربع باغ کا ہر ضلع 7 میٹر ہے۔ اس کا رقبہ کیا ہے؟|49 مربع میٹر
Which gas do plants take in for photosynthesis?|Carbon dioxide|پودے ضیائی تالیف کے لیے کون سی گیس جذب کرتے ہیں؟|کاربن ڈائی آکسائیڈ
How many bytes are in one kibibyte (KiB)?|1024|ایک کیبی بائٹ (KiB) میں کتنے بائٹ ہوتے ہیں؟|1024
A box contains only red and blue beads. No counts are given. Can you tell which colour is more common? Explain briefly.|No, the counts are unknown.|ڈبے میں صرف سرخ اور نیلے موتی ہیں۔ تعداد نہیں بتائی گئی۔ کیا معلوم ہے کون سا رنگ زیادہ ہے؟ وجہ بتائیں۔|نہیں، دونوں رنگوں کی تعداد معلوم نہیں۔
State one difference between weather and climate.|Weather describes short-term conditions, climate long-term patterns.|موسم اور آب و ہوا میں ایک فرق بتائیں۔|موسم قلیل مدتی کیفیت ہے جبکہ آب و ہوا طویل مدتی رجحان ہے۔
A notebook costs 240 rupees before a 15 percent discount. What is the sale price?|204 rupees|ایک کاپی کی قیمت 240 روپے ہے۔ 15 فیصد رعایت کے بعد قیمت کیا ہو گی؟|204 روپے
Which is larger, 0.8 or 0.75? Give only the number.|0.8|0.8 اور 0.75 میں سے بڑی قدر کون سی ہے؟ صرف عدد لکھیں۔|0.8
Why do we see lightning before hearing thunder?|Light travels faster than sound.|بجلی کی چمک گرج سے پہلے کیوں دکھائی دیتی ہے؟|روشنی کی رفتار آواز سے زیادہ ہے۔
Name the first month of the Islamic calendar.|Muharram|اسلامی تقویم کا پہلا مہینہ کون سا ہے؟|محرم
In the sentence “The child opened the door”, what did the child open?|The door|جملہ پڑھیں۔ بچے نے دروازہ کھولا۔ بچے نے کیا کھولا؟|دروازہ
If every tulip is a flower, does it follow that every flower is a tulip? Explain.|No, other flowers exist, such as roses.|اگر ہر گل لالہ ایک پھول ہے تو کیا ہر پھول گل لالہ ہے؟ وجہ بتائیں۔|نہیں، گلاب بھی پھول ہے لیکن گل لالہ نہیں۔
Convert 2.5 litres into millilitres.|2500 mL|ڈھائی لیٹر میں کتنے ملی لیٹر ہوتے ہیں؟|2500 ملی لیٹر
The museum closes every Monday. Today is Monday. Is it open today?|No|عجائب گھر ہر پیر کو بند ہوتا ہے۔ آج پیر ہے۔ کیا آج یہ کھلا ہے؟|نہیں"""

SUM = """The library normally closes at five. During exams it will stay open until eight on weekdays. Weekend hours will stay the same.|The library will stay open until eight on exam weekdays only.|کتب خانہ عموماً پانچ بجے بند ہوتا ہے۔ امتحانات کے دوران کام کے دنوں میں آٹھ بجے تک کھلا رہے گا۔ ہفتہ اور اتوار کے اوقات وہی رہیں گے۔|امتحانات میں کتب خانہ صرف کام کے دنوں میں آٹھ بجے تک کھلے گا۔
Heavy rain damaged the east bridge. Engineers are inspecting it. Buses will use the west bridge until repairs are finished.|Buses will use the west bridge while the rain-damaged east bridge is repaired.|تیز بارش سے مشرقی پل کو نقصان پہنچا۔ ماہرین معائنہ کر رہے ہیں۔ مرمت تک بسیں مغربی پل سے گزریں گی۔|مشرقی پل کی مرمت تک بسیں مغربی پل استعمال کریں گی۔
The school planted 80 trees last winter. Sixty survived the dry season. Pupils will water the remaining trees in shifts.|Pupils will take turns watering the 60 surviving trees.|اسکول نے پچھلی سردیوں میں 80 درخت لگائے۔ خشک موسم کے بعد 60 باقی بچے۔ طلبہ باری باری ان کو پانی دیں گے۔|طلبہ بچ جانے والے 60 درختوں کو باری باری پانی دیں گے۔
A bakery used to discard unsold bread. It now donates fresh leftovers to a shelter each evening. Volunteers collect the bread at closing time.|The bakery now donates leftover bread to a shelter each evening.|ایک بیکری پہلے بچی ہوئی روٹی پھینک دیتی تھی۔ اب ہر شام تازہ بچی روٹی پناہ گاہ کو دیتی ہے۔ رضاکار دکان بند ہوتے وقت اسے لے جاتے ہیں۔|بیکری ہر شام بچی ہوئی روٹی پناہ گاہ کو دیتی ہے۔
The science fair was planned for Friday. A power outage forced a delay. The fair will take place on Sunday in the same hall.|A power outage moved the fair to Sunday in the same hall.|سائنس میلہ جمعے کو ہونا تھا۔ بجلی بند ہونے سے تاخیر ہوئی۔ اب میلہ اتوار کو اسی ہال میں ہو گا۔|بجلی کی بندش کے باعث میلہ اسی ہال میں اتوار کو ہو گا۔
Residents complained about litter near the lake. The council installed bins at three entrances. Volunteers will clean the shore monthly.|New bins and monthly cleanups will tackle lakeside litter.|جھیل کنارے کچرے کی شکایت ہوئی۔ کونسل نے تین داخلی راستوں پر کوڑے دان رکھے۔ رضاکار ہر ماہ کنارے کی صفائی کریں گے۔|جھیل پر کچرا کم کرنے کے لیے کوڑے دان رکھے گئے اور ماہانہ صفائی ہو گی۔
The team tested two irrigation systems. Both produced similar yields. The second used less water, so the farmers chose it.|Farmers chose the second system because it saved water without reducing yields.|ٹیم نے آب پاشی کے دو نظام آزمائے۔ پیداوار تقریباً یکساں رہی۔ دوسرے نظام میں پانی کم لگا، اس لیے کسانوں نے اسے چنا۔|کسانوں نے یکساں پیداوار اور کم پانی کی وجہ سے دوسرا نظام چنا۔
The museum is renovating its main gallery. That room is closed for six weeks. Visitors can still enter the courtyard and the history wing.|Only the main gallery is closed for six weeks during renovations.|عجائب گھر کی مرکزی گیلری کی مرمت ہو رہی ہے۔ یہ چھ ہفتے بند رہے گی۔ صحن اور تاریخ کا حصہ کھلے ہیں۔|مرمت کے لیے مرکزی گیلری چھ ہفتے بند ہے جبکہ باقی مذکورہ حصے کھلے ہیں۔
The bus company tried a route to the hospital. More than 300 people used it daily. The company made the route permanent.|High daily use made the trial hospital bus route permanent.|بس کمپنی نے ہسپتال کا آزمائشی راستہ شروع کیا۔ روزانہ 300 سے زیادہ افراد نے سفر کیا۔ کمپنی نے راستہ مستقل کر دیا۔|زیادہ مسافروں کی وجہ سے ہسپتال کا بس روٹ مستقل کر دیا گیا۔
The old market lost power at noon. Technicians replaced a damaged cable. Shops reopened at three when electricity returned.|Shops reopened at three after a damaged power cable was replaced.|پرانی منڈی میں دوپہر کو بجلی چلی گئی۔ عملے نے خراب تار بدلا۔ تین بجے بجلی آنے پر دکانیں دوبارہ کھل گئیں۔|خراب تار بدلنے سے بجلی بحال ہوئی اور تین بجے دکانیں کھل گئیں۔
A local club offered free coding lessons for girls. All 25 places filled in a day. A second class will open next month.|The club will add another free coding class for girls after high demand.|مقامی کلب نے لڑکیوں کو مفت کوڈنگ سکھانے کا اعلان کیا۔ تمام 25 نشستیں ایک دن میں بھر گئیں۔ اگلے ماہ دوسری جماعت شروع ہو گی۔|زیادہ مانگ کے باعث لڑکیوں کے لیے مفت کوڈنگ کی دوسری کلاس شروع ہو گی۔
The town replaced old streetlights with LEDs. Power use fell by a third. The savings will fund repairs to footpaths.|Energy savings from LED lights will pay for footpath repairs.|قصبے میں پرانی بتیاں ہٹا کر ایل ای ڈی لگائی گئیں۔ بجلی کا استعمال ایک تہائی کم ہوا۔ بچت سے پیدل راستوں کی مرمت ہو گی۔|ایل ای ڈی سے ہونے والی بچت پیدل راستوں کی مرمت پر خرچ ہو گی۔
A village clinic bought a van. Nurses will visit remote homes every Tuesday. Patients can book visits by phone.|The clinic will send nurses to remote homes on Tuesdays by phone appointment.|گاؤں کے مرکز صحت نے وین خریدی ہے۔ نرسیں ہر منگل دور دراز گھروں میں جائیں گی۔ مریض فون پر وقت لے سکتے ہیں۔|مریض منگل کو گھر پر نرس کے دورے کے لیے فون پر وقت لے سکتے ہیں۔
Strong winds cancelled the outdoor concert. Organizers could not secure another date. Ticket holders will receive full refunds.|The cancelled concert will not be rescheduled and tickets will be refunded.|تیز ہوا سے کھلے میدان کا کنسرٹ منسوخ ہوا۔ منتظمین نئی تاریخ نہ لے سکے۔ ٹکٹ کی پوری رقم واپس ہو گی۔|منسوخ کنسرٹ کی نئی تاریخ نہیں ملی اس لیے رقم واپس ہو گی۔
A shop began charging for plastic bags in May. Bag use fell by half in June. The owner plans to keep the charge.|The shop will keep charging for bags after usage halved.|دکان نے مئی میں پلاسٹک کے تھیلوں کی قیمت لینا شروع کی۔ جون میں استعمال آدھا رہ گیا۔ مالک قیمت لینا جاری رکھے گا۔|تھیلوں کا استعمال آدھا ہونے پر دکاندار ان کی قیمت لیتا رہے گا۔"""

TRANS = """Please return the blue folder before noon.|براہ کرم نیلی فائل دوپہر سے پہلے واپس کر دیں۔
The last bus has already left.|آخری بس جا چکی ہے۔
If it rains tomorrow, the match will be postponed.|اگر کل بارش ہوئی تو میچ ملتوی ہو جائے گا۔
She has been teaching here for three years.|وہ تین سال سے یہاں پڑھا رہی ہیں۔
Do not open the gate until the bell rings.|گھنٹی بجنے تک دروازہ نہ کھولیں۔
Could you show me the way to the railway station?|کیا آپ مجھے ریلوے اسٹیشن کا راستہ بتا سکتے ہیں؟
Only twelve tickets were sold on Tuesday.|منگل کو صرف بارہ ٹکٹ فروخت ہوئے۔
Despite the fog, the flight landed safely.|دھند کے باوجود پرواز بحفاظت اتر گئی۔
We need both clean water and reliable electricity.|ہمیں صاف پانی اور قابل اعتماد بجلی دونوں کی ضرورت ہے۔
The meeting was moved from Lahore to Multan.|اجلاس لاہور سے ملتان منتقل کر دیا گیا۔
My sister prefers tea without sugar.|میری بہن بغیر چینی کی چائے پسند کرتی ہے۔
The children were reading when the lights went out.|جب بجلی گئی تو بچے پڑھ رہے تھے۔
This road is twice as long as the old one.|یہ سڑک پرانی سڑک سے دو گنا لمبی ہے۔
I have not received your message yet.|مجھے ابھی تک آپ کا پیغام نہیں ملا۔
Please save a copy of the report on this computer.|براہ کرم رپورٹ کی ایک نقل اس کمپیوٹر پر محفوظ کر دیں۔"""

def build():
    rows=[]
    for task,data in [('qa',QA),('summary',SUM),('translation',TRANS)]:
        for i,line in enumerate(data.splitlines(),1):
            fields=line.split('|')
            if task=='translation':
                en,ur=fields
                pairs=[('اس جملے کا صرف انگریزی ترجمہ لکھیں۔\n'+ur,en),
                       ('Translate into Urdu. Return only the translation.\n'+en,ur)]
            else:
                p,a,q,b=fields
                if task=='summary':
                    p='Summarize in one English sentence.\n'+p
                    q='ایک اردو جملے میں خلاصہ لکھیں۔\n'+q
                pairs=[(p,a),(q,b)]
            for lang,(prompt,ref) in zip(('en','ur'),pairs):
                rows.append(dict(id=f'{task}-{i:02}-{lang}',task=task,lang=lang,prompt=prompt,reference=ref))
    return rows

if __name__=='__main__':
    Path(__file__).with_name('prompts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in build()))
