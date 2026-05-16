"""
Dataset Generator: Creates a clean, realistic USDA-style nutrition dataset.
Swap this CSV with IFCT data for Indian food localization.
"""
import pandas as pd
import numpy as np

def generate_usda_dataset() -> pd.DataFrame:
    """
    Generates a ~200-item nutrition dataset mimicking USDA Food Composition format.
    Columns: food_name, food_group, calories, protein_g, carbs_g, fat_g,
             fiber_g, sugar_g, sodium_mg, glycemic_index, is_dairy, is_gluten,
             is_nuts, is_shellfish, is_eggs, is_soy, is_vegan, is_vegetarian
    """
    np.random.seed(42)

    foods = [
        # --- PROTEINS ---
        ("Chicken Breast (grilled)", "Poultry", 165, 31.0, 0.0, 3.6, 0.0, 0.0, 74, 0, False, False, False, False, False, False, False, False),
        ("Turkey Breast (roasted)", "Poultry", 135, 30.1, 0.0, 1.0, 0.0, 0.0, 70, 0, False, False, False, False, False, False, False, False),
        ("Salmon (baked)", "Fish", 208, 28.0, 0.0, 12.4, 0.0, 0.0, 59, 0, False, False, False, False, False, False, False, False),
        ("Tuna (canned in water)", "Fish", 116, 25.5, 0.0, 1.0, 0.0, 0.0, 337, 0, False, False, False, False, False, False, False, False),
        ("Cod (baked)", "Fish", 105, 22.8, 0.0, 0.9, 0.0, 0.0, 78, 0, False, False, False, False, False, False, False, False),
        ("Tilapia (baked)", "Fish", 128, 26.2, 0.0, 2.7, 0.0, 0.0, 56, 0, False, False, False, False, False, False, False, False),
        ("Shrimp (boiled)", "Shellfish", 99, 24.0, 0.2, 0.3, 0.0, 0.0, 224, 0, False, False, False, True, False, False, False, False),
        ("Crab (steamed)", "Shellfish", 97, 19.4, 0.0, 1.8, 0.0, 0.0, 912, 0, False, False, False, True, False, False, False, False),
        ("Lobster (steamed)", "Shellfish", 98, 20.5, 1.3, 0.6, 0.0, 0.0, 380, 0, False, False, False, True, False, False, False, False),
        ("Eggs (whole, boiled)", "Eggs", 155, 12.6, 1.1, 10.6, 0.0, 1.1, 124, 0, False, False, False, False, True, False, False, True),
        ("Egg Whites", "Eggs", 52, 10.9, 0.7, 0.2, 0.0, 0.7, 166, 0, False, False, False, False, True, False, False, True),
        ("Lean Beef (sirloin)", "Red Meat", 207, 26.0, 0.0, 11.0, 0.0, 0.0, 60, 0, False, False, False, False, False, False, False, False),
        ("Lean Ground Beef (93%)", "Red Meat", 218, 26.1, 0.0, 12.7, 0.0, 0.0, 76, 0, False, False, False, False, False, False, False, False),
        ("Pork Tenderloin", "Pork", 143, 26.2, 0.0, 3.5, 0.0, 0.0, 68, 0, False, False, False, False, False, False, False, False),
        ("Lamb (lean)", "Red Meat", 218, 27.0, 0.0, 12.0, 0.0, 0.0, 72, 0, False, False, False, False, False, False, False, False),

        # --- DAIRY ---
        ("Greek Yogurt (plain, 0%)", "Dairy", 59, 10.0, 3.6, 0.4, 0.0, 3.2, 36, 30, True, False, False, False, False, False, False, True),
        ("Cottage Cheese (low-fat)", "Dairy", 98, 11.1, 3.4, 2.3, 0.0, 2.7, 364, 10, True, False, False, False, False, False, False, True),
        ("Cheddar Cheese", "Dairy", 402, 24.9, 1.3, 33.1, 0.0, 0.5, 621, 0, True, False, False, False, False, False, False, True),
        ("Mozzarella (part-skim)", "Dairy", 254, 24.3, 2.8, 15.9, 0.0, 1.0, 466, 0, True, False, False, False, False, False, False, True),
        ("Whole Milk", "Dairy", 61, 3.2, 4.8, 3.3, 0.0, 5.1, 43, 27, True, False, False, False, False, False, False, True),
        ("Skim Milk", "Dairy", 35, 3.5, 5.0, 0.2, 0.0, 5.1, 52, 32, True, False, False, False, False, False, False, True),
        ("Butter", "Dairy", 717, 0.9, 0.1, 81.1, 0.0, 0.1, 714, 0, True, False, False, False, False, False, False, True),
        ("Ricotta Cheese", "Dairy", 174, 11.3, 6.5, 12.0, 0.0, 0.3, 84, 0, True, False, False, False, False, False, False, True),

        # --- PLANT PROTEINS ---
        ("Tofu (firm)", "Soy", 76, 8.1, 1.9, 4.8, 0.3, 0.5, 7, 15, False, False, False, False, False, True, True, True),
        ("Tempeh", "Soy", 193, 18.5, 9.4, 10.8, 0.0, 0.0, 14, 0, False, False, False, False, False, True, True, True),
        ("Edamame", "Soy", 121, 11.9, 8.9, 5.2, 5.2, 2.2, 6, 18, False, False, False, False, False, True, True, True),
        ("Lentils (cooked)", "Legumes", 116, 9.0, 20.1, 0.4, 7.9, 1.8, 2, 32, False, False, False, False, False, False, True, True),
        ("Chickpeas (cooked)", "Legumes", 164, 8.9, 27.4, 2.6, 7.6, 4.8, 7, 28, False, False, False, False, False, False, True, True),
        ("Black Beans (cooked)", "Legumes", 132, 8.9, 23.7, 0.5, 8.7, 0.3, 2, 30, False, False, False, False, False, False, True, True),
        ("Kidney Beans (cooked)", "Legumes", 127, 8.7, 22.8, 0.5, 6.4, 0.3, 2, 29, False, False, False, False, False, False, True, True),
        ("White Beans (cooked)", "Legumes", 139, 9.7, 25.1, 0.4, 6.3, 0.3, 5, 31, False, False, False, False, False, False, True, True),
        ("Peas (green, cooked)", "Legumes", 84, 5.4, 15.6, 0.2, 5.5, 5.9, 3, 48, False, False, False, False, False, False, True, True),
        ("Hemp Seeds", "Seeds", 553, 31.6, 8.7, 48.8, 4.0, 1.5, 5, 0, False, False, False, False, False, False, True, True),
        ("Pumpkin Seeds", "Seeds", 559, 30.2, 10.7, 49.1, 6.0, 1.4, 7, 0, False, False, False, False, False, False, True, True),
        ("Sunflower Seeds", "Seeds", 584, 20.8, 20.0, 51.5, 8.6, 2.6, 3, 0, False, False, False, False, False, False, True, True),

        # --- NUTS ---
        ("Almonds", "Nuts", 579, 21.2, 21.6, 49.9, 12.5, 4.4, 1, 0, False, False, True, False, False, False, True, True),
        ("Walnuts", "Nuts", 654, 15.2, 13.7, 65.2, 6.7, 2.6, 2, 0, False, False, True, False, False, False, True, True),
        ("Cashews", "Nuts", 553, 18.2, 30.2, 43.8, 3.3, 5.9, 12, 22, False, False, True, False, False, False, True, True),
        ("Peanut Butter", "Nuts", 588, 25.1, 20.1, 50.4, 6.0, 9.2, 429, 14, False, False, True, False, False, False, True, True),
        ("Peanuts (dry roasted)", "Nuts", 585, 23.7, 21.5, 49.2, 8.0, 4.4, 813, 14, False, False, True, False, False, False, True, True),
        ("Brazil Nuts", "Nuts", 659, 14.3, 11.7, 67.1, 7.5, 2.3, 3, 0, False, False, True, False, False, False, True, True),
        ("Pecans", "Nuts", 691, 9.2, 13.9, 72.0, 9.6, 3.9, 0, 0, False, False, True, False, False, False, True, True),
        ("Pistachios", "Nuts", 562, 20.3, 27.2, 45.3, 10.3, 7.7, 0, 15, False, False, True, False, False, False, True, True),

        # --- GRAINS & CARBS ---
        ("Brown Rice (cooked)", "Grains", 216, 4.5, 44.8, 1.8, 3.5, 0.7, 10, 50, False, False, False, False, False, False, True, True),
        ("White Rice (cooked)", "Grains", 206, 4.3, 44.5, 0.4, 0.6, 0.1, 9, 72, False, False, False, False, False, False, True, True),
        ("Quinoa (cooked)", "Grains", 120, 4.4, 21.3, 1.9, 2.8, 0.9, 7, 53, False, False, False, False, False, False, True, True),
        ("Oats (rolled, cooked)", "Grains", 166, 5.9, 28.1, 3.6, 4.0, 0.5, 9, 55, False, True, False, False, False, False, True, True),
        ("Whole Wheat Bread", "Bread", 247, 13.0, 41.3, 3.4, 6.9, 5.6, 450, 71, False, True, False, False, False, False, True, True),
        ("White Bread", "Bread", 265, 9.0, 49.2, 3.2, 2.7, 5.7, 491, 75, False, True, False, False, False, False, True, True),
        ("Sourdough Bread", "Bread", 267, 9.0, 51.1, 2.2, 2.0, 3.2, 516, 54, False, True, False, False, False, False, True, True),
        ("Pasta (whole wheat, cooked)", "Pasta", 174, 7.5, 37.2, 0.8, 4.2, 0.6, 4, 42, False, True, False, False, False, False, True, True),
        ("Pasta (white, cooked)", "Pasta", 158, 5.8, 30.9, 0.9, 1.8, 0.6, 1, 50, False, True, False, False, False, False, True, True),
        ("Sweet Potato (baked)", "Starchy Veg", 103, 2.3, 23.6, 0.1, 3.8, 7.4, 41, 63, False, False, False, False, False, False, True, True),
        ("Potato (baked)", "Starchy Veg", 161, 4.3, 36.6, 0.2, 3.8, 1.9, 17, 78, False, False, False, False, False, False, True, True),
        ("Corn (yellow, cooked)", "Starchy Veg", 96, 3.4, 21.0, 1.5, 2.4, 3.2, 15, 52, False, False, False, False, False, False, True, True),

        # --- VEGETABLES ---
        ("Broccoli (steamed)", "Vegetables", 55, 3.7, 11.2, 0.6, 5.1, 2.2, 41, 15, False, False, False, False, False, False, True, True),
        ("Spinach (raw)", "Vegetables", 23, 2.9, 3.6, 0.4, 2.2, 0.4, 79, 15, False, False, False, False, False, False, True, True),
        ("Kale (raw)", "Vegetables", 50, 3.3, 10.0, 0.7, 2.0, 0.0, 53, 15, False, False, False, False, False, False, True, True),
        ("Cauliflower (steamed)", "Vegetables", 23, 1.9, 4.5, 0.1, 2.3, 2.1, 15, 15, False, False, False, False, False, False, True, True),
        ("Asparagus (steamed)", "Vegetables", 22, 2.4, 4.0, 0.2, 2.1, 1.9, 14, 15, False, False, False, False, False, False, True, True),
        ("Bell Pepper (red)", "Vegetables", 31, 1.0, 7.2, 0.3, 2.1, 4.2, 4, 15, False, False, False, False, False, False, True, True),
        ("Cucumber", "Vegetables", 15, 0.6, 3.6, 0.1, 0.5, 1.7, 2, 15, False, False, False, False, False, False, True, True),
        ("Tomato", "Vegetables", 18, 0.9, 3.9, 0.2, 1.2, 2.6, 5, 30, False, False, False, False, False, False, True, True),
        ("Zucchini", "Vegetables", 17, 1.2, 3.1, 0.3, 1.0, 2.5, 8, 15, False, False, False, False, False, False, True, True),
        ("Mushrooms (cremini)", "Vegetables", 22, 3.1, 3.3, 0.4, 0.6, 1.7, 6, 15, False, False, False, False, False, False, True, True),
        ("Onion", "Vegetables", 40, 1.1, 9.3, 0.1, 1.7, 4.2, 4, 10, False, False, False, False, False, False, True, True),
        ("Garlic", "Vegetables", 149, 6.4, 33.1, 0.5, 2.1, 1.0, 17, 10, False, False, False, False, False, False, True, True),
        ("Avocado", "Fruits", 160, 2.0, 8.5, 14.7, 6.7, 0.7, 7, 10, False, False, False, False, False, False, True, True),

        # --- FRUITS ---
        ("Banana", "Fruits", 89, 1.1, 22.8, 0.3, 2.6, 12.2, 1, 62, False, False, False, False, False, False, True, True),
        ("Apple", "Fruits", 52, 0.3, 13.8, 0.2, 2.4, 10.4, 1, 36, False, False, False, False, False, False, True, True),
        ("Blueberries", "Fruits", 57, 0.7, 14.5, 0.3, 2.4, 10.0, 1, 53, False, False, False, False, False, False, True, True),
        ("Strawberries", "Fruits", 32, 0.7, 7.7, 0.3, 2.0, 4.9, 1, 40, False, False, False, False, False, False, True, True),
        ("Orange", "Fruits", 47, 0.9, 11.8, 0.1, 2.4, 9.4, 0, 42, False, False, False, False, False, False, True, True),
        ("Mango", "Fruits", 60, 0.8, 15.0, 0.4, 1.6, 13.7, 2, 51, False, False, False, False, False, False, True, True),
        ("Grapes", "Fruits", 69, 0.7, 18.1, 0.2, 0.9, 15.5, 2, 46, False, False, False, False, False, False, True, True),
        ("Watermelon", "Fruits", 30, 0.6, 7.6, 0.2, 0.4, 6.2, 1, 76, False, False, False, False, False, False, True, True),

        # --- HEALTHY FATS & OILS ---
        ("Olive Oil (extra virgin)", "Oils", 884, 0.0, 0.0, 100.0, 0.0, 0.0, 2, 0, False, False, False, False, False, False, True, True),
        ("Coconut Oil", "Oils", 892, 0.0, 0.0, 100.0, 0.0, 0.0, 0, 0, False, False, False, False, False, False, True, True),
        ("Flaxseeds", "Seeds", 534, 18.3, 28.9, 42.2, 27.3, 1.5, 30, 35, False, False, False, False, False, False, True, True),
        ("Chia Seeds", "Seeds", 486, 16.5, 42.1, 30.7, 34.4, 0.0, 16, 1, False, False, False, False, False, False, True, True),
        ("Tahini (sesame paste)", "Seeds", 595, 17.0, 21.2, 53.8, 9.3, 0.5, 115, 0, False, False, False, False, False, False, True, True),

        # --- INDIAN FOODS (ready for IFCT swap) ---
        ("Masoor Dal (red lentil, cooked)", "Indian Legumes", 116, 9.0, 20.0, 0.4, 7.9, 1.5, 5, 32, False, False, False, False, False, False, True, True),
        ("Moong Dal (green gram, cooked)", "Indian Legumes", 105, 7.0, 19.0, 0.4, 7.6, 1.3, 4, 29, False, False, False, False, False, False, True, True),
        ("Chana Dal (split chickpea)", "Indian Legumes", 164, 8.9, 27.4, 2.6, 7.6, 4.8, 7, 28, False, False, False, False, False, False, True, True),
        ("Paneer (Indian Cottage Cheese)", "Indian Dairy", 265, 18.3, 3.6, 20.8, 0.0, 0.0, 20, 0, True, False, False, False, False, False, False, True),
        ("Roti (whole wheat, 1 piece)", "Indian Grains", 71, 2.7, 15.5, 0.4, 2.7, 0.0, 1, 62, False, True, False, False, False, False, True, True),
        ("Basmati Rice (cooked)", "Indian Grains", 191, 4.4, 43.0, 0.4, 0.7, 0.0, 1, 58, False, False, False, False, False, False, True, True),
        ("Idli (2 pieces)", "Indian Grains", 132, 4.2, 27.6, 0.3, 1.0, 0.0, 310, 60, False, False, False, False, False, False, True, True),
        ("Dosa (plain)", "Indian Grains", 168, 4.9, 28.2, 4.2, 0.0, 0.0, 436, 55, False, False, False, False, False, False, True, True),
        ("Curd/Dahi (plain yogurt)", "Indian Dairy", 98, 11.0, 3.4, 4.5, 0.0, 3.2, 36, 35, True, False, False, False, False, False, False, True),
        ("Amla (Indian Gooseberry)", "Indian Fruits", 44, 0.9, 10.2, 0.6, 4.3, 0.0, 1, 25, False, False, False, False, False, False, True, True),
        ("Bitter Gourd (Karela)", "Indian Vegetables", 17, 1.0, 3.7, 0.2, 2.8, 0.0, 5, 15, False, False, False, False, False, False, True, True),
        ("Fenugreek Seeds (Methi)", "Indian Spices", 323, 23.0, 58.4, 6.4, 24.6, 0.0, 67, 25, False, False, False, False, False, False, True, True),
        ("Turmeric (ground)", "Indian Spices", 312, 9.7, 67.1, 3.3, 22.7, 3.2, 38, 0, False, False, False, False, False, False, True, True),
        ("Coconut (fresh, grated)", "Indian Extras", 354, 3.3, 15.2, 33.5, 9.0, 6.2, 20, 45, False, False, False, False, False, False, True, True),
        ("Sambar (lentil veg stew)", "Indian Dishes", 75, 4.2, 11.2, 1.2, 3.1, 2.0, 280, 30, False, False, False, False, False, False, True, True),

        # --- PROCESSED / SPECIAL ---
        ("Whey Protein Powder", "Supplements", 371, 80.0, 5.0, 3.5, 0.0, 4.0, 260, 0, True, False, False, False, False, False, False, False),
        ("Pea Protein Powder", "Supplements", 360, 80.0, 7.0, 3.0, 1.0, 1.0, 390, 0, False, False, False, False, False, False, True, True),
        ("Protein Bar (generic)", "Snacks", 220, 20.0, 25.0, 7.0, 5.0, 12.0, 190, 0, True, True, True, False, False, True, False, False),
        ("Granola Bar", "Snacks", 193, 4.4, 29.4, 7.6, 1.5, 11.9, 116, 57, False, True, True, False, False, False, False, True),
        ("Dark Chocolate (85%)", "Snacks", 598, 8.1, 45.9, 43.1, 10.9, 23.8, 20, 23, True, False, False, False, False, False, True, True),
        ("Hummus", "Spreads", 177, 4.9, 20.1, 8.6, 6.0, 0.4, 379, 6, False, False, True, False, False, False, True, True),
    ]

    columns = [
        "food_name", "food_group", "calories", "protein_g", "carbs_g", "fat_g",
        "fiber_g", "sugar_g", "sodium_mg", "glycemic_index",
        "is_dairy", "is_gluten", "is_nuts", "is_shellfish", "is_eggs", "is_soy",
        "is_vegan", "is_vegetarian"
    ]

    df = pd.DataFrame(foods, columns=columns)

    # Convert boolean strings to bool
    bool_cols = ["is_dairy", "is_gluten", "is_nuts", "is_shellfish", "is_eggs", "is_soy", "is_vegan", "is_vegetarian"]
    for col in bool_cols:
        df[col] = df[col].astype(bool)

    return df


if __name__ == "__main__":
    df = generate_usda_dataset()
    df.to_csv("/home/claude/ai_dietician/data/usda_nutrition.csv", index=False)
    print(f"Dataset generated: {len(df)} foods across {df['food_group'].nunique()} food groups")
    print(df.dtypes)
