import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SECRET_KEY"))

# อ่านจุดจอดทั้งหมด
print("ก่อน:", supabase.table("parking_zones").select("*").execute().data)

# สมมติ YOLO นับได้ 21 คัน อัปเดตจุดที่ id = 1
supabase.table("parking_zones").update({"occupied": 21, "updated_at": "now()"}).eq("id", 1).execute()

print("หลัง:", supabase.table("parking_zones").select("*").execute().data)