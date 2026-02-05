# فحص النصوص (نسخة V3)

إعداد: أخوكم أحمد الشمري | الجامعة السعودية الإلكترونية

أداة عربية:
- **فحص متقدم** بمؤشرات أسلوبية متعددة + خيار **حساسية الفحص** + زر نسخ للتقرير
- **تحسين/أنسنة** النص (تحرير أسلوبي لرفع الوضوح وسلاسة القراءة) + زر نسخ + نصائح

> ملاحظة: لا توجد أداة تجزم 100% بمصدر النص. النتائج إرشادية.

## التشغيل محليًا
```bash
pip install -r requirements.txt
streamlit run app.py
```

## النشر برابط عبر Streamlit Community Cloud
1) ارفع الملفات (app.py, requirements.txt) على GitHub في مستودع (Repository)
2) افتح Streamlit Community Cloud
3) Deploy an app
4) اختر المستودع والفرع (عادة main) وحدد ملف التشغيل app.py
5) سيظهر رابط عام مثل:
https://your-app-name.streamlit.app
