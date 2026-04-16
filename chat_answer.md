# Qwen3-VL-4B PrefixKV 测试报告

## 运行结论
- 3条测试: 成功
- 100条测试: 成功（通过图像边长限制避免OOM）

## 结果文件
- 3条总结果: logs/qwen3-vl-4b-mmvet-smoke3/prefixkv/0.2/2026-04-02-16-21-31.txt
- 3条明细: logs/qwen3-vl-4b-mmvet-smoke3/prefixkv/0.2/2026-04-02-16-21-31_details.jsonl
- 3条预览: logs/qwen3-vl-4b-mmvet-smoke3/prefixkv/0.2/2026-04-02-16-21-31_preview.json
- 100条总结果: logs/qwen3-vl-4b-mmvet-100/prefixkv/0.2/2026-04-02-16-24-43.txt
- 100条明细: logs/qwen3-vl-4b-mmvet-100/prefixkv/0.2/2026-04-02-16-24-43_details.jsonl
- 100条预览(前三条): logs/qwen3-vl-4b-mmvet-100/prefixkv/0.2/2026-04-02-16-24-43_preview.json

## 3条测试总结果原文
```text
Args:
{
  "model_path": "./models/Qwen3-VL-4B-Thinking",
  "data_path": "./data/mm-vet/mm-vet.json",
  "image_path": "./data/mm-vet/images",
  "load_8bit": false,
  "load_4bit": false,
  "start_size": 1,
  "recent_size": 2047,
  "eval_samples": 3,
  "exp_name": "qwen3-vl-4b-mmvet-smoke3/prefixkv/0.2",
  "method": "prefixkv",
  "ratio": 0.2,
  "profile": false,
  "local_files_only": true,
  "preview_samples": 3
}
278.0
```

## 100条测试总结果原文
```text
Args:
{
  "model_path": "./models/Qwen3-VL-4B-Thinking",
  "data_path": "./data/mm-vet/mm-vet.json",
  "image_path": "./data/mm-vet/images",
  "load_8bit": false,
  "load_4bit": false,
  "start_size": 1,
  "recent_size": 2047,
  "eval_samples": 100,
  "exp_name": "qwen3-vl-4b-mmvet-100/prefixkv/0.2",
  "method": "prefixkv",
  "ratio": 0.2,
  "profile": false,
  "local_files_only": true,
  "preview_samples": 3,
  "max_image_size": 768
}
664.0
```

## 前三条完整测试内容（来自100条运行）
```json
[
  {
    "question": "What is the price for tomatoes?",
    "answer": "eight<OR>8.0",
    "image": "v1_23.png",
    "token_len": 7,
    "sample_ppl": 4051.072509765625
  },
  {
    "question": "What will the girl on the right write on the board?",
    "answer": "14<OR>=14",
    "image": "v1_8.png",
    "token_len": 7,
    "sample_ppl": 2778.558349609375
  },
  {
    "question": "What is the total price for a bottle of Merlot and a bottle of Cabernet shown in the image?",
    "answer": "249.98",
    "image": "v1_11.jpg",
    "token_len": 6,
    "sample_ppl": 192.06089782714844
  }
]```

## 前100条完整测试内容（全部JSONL原文）
```jsonl
{"question": "What is the price for tomatoes?", "answer": "eight<OR>8.0", "image": "v1_23.png", "token_len": 7, "sample_ppl": 4051.072509765625}
{"question": "What will the girl on the right write on the board?", "answer": "14<OR>=14", "image": "v1_8.png", "token_len": 7, "sample_ppl": 2778.558349609375}
{"question": "What is the total price for a bottle of Merlot and a bottle of Cabernet shown in the image?", "answer": "249.98", "image": "v1_11.jpg", "token_len": 6, "sample_ppl": 192.06089782714844}
{"question": "Find the pattern of how the \"X\" operator is redefined, and answer the given equation in the image.", "answer": "13<OR>=13", "image": "v1_7.png", "token_len": 7, "sample_ppl": 2552.59619140625}
{"question": "In which direction does the living room window face?", "answer": "north", "image": "v1_48.jpg", "token_len": 1, "sample_ppl": 7344699211776.0}
{"question": "I am getting one funghi pizza and one prosciutto pizza. How much should I pay in total?", "answer": "14.8<OR>14,8", "image": "v1_13.jpg", "token_len": 11, "sample_ppl": 370.14141845703125}
{"question": "What is d in the last equation?", "answer": "1.25<OR>=1.25<OR>5/4", "image": "v1_1.png", "token_len": 17, "sample_ppl": 120.2197036743164}
{"question": "What are all the scene text in the image?", "answer": "5:30PM<AND>88%<AND>Mario Kart 8 Deluxe<AND>MARIO KART 8 DELUXE<AND>SUPER MARIO ODYSSEY<AND>THE LEGEND OF ZELDA<AND>BREATH OF WILD<AND>Options<AND>Start", "image": "v1_91.jpg", "token_len": 66, "sample_ppl": 5.651212215423584}
{"question": "What is the brand of this device?", "answer": "MOTOROLA", "image": "v1_94.jpg", "token_len": 3, "sample_ppl": 38311.59375}
{"question": "What is the average wait time to climb out of bed?", "answer": "15 min", "image": "v1_54.png", "token_len": 3, "sample_ppl": 136341.359375}
{"question": "What is the gasoline price?", "answer": "4.299<OR>4.3", "image": "v1_16.jpg", "token_len": 11, "sample_ppl": 223.770751953125}
{"question": "What percentage does salary contribute to total income?", "answer": "56.2<OR>0.562", "image": "v1_62.png", "token_len": 12, "sample_ppl": 288.6344909667969}
{"question": "What is the solution if the lamp is plugged in and the bulb has burned out?", "answer": "replace blub", "image": "v1_52.png", "token_len": 3, "sample_ppl": 761441.625}
{"question": "What is the last strategy given in the image?", "answer": "make a song", "image": "v1_41.png", "token_len": 3, "sample_ppl": 5283.947265625}
{"question": "What is this banknote?", "answer": "ten pound<OR>10 pound<OR>British pound", "image": "v1_80.jpg", "token_len": 13, "sample_ppl": 303.6085510253906}
{"question": "What is x in the equation?", "answer": "0.75<OR>=0.75<OR>3/4", "image": "v1_1.png", "token_len": 17, "sample_ppl": 127.56768798828125}
{"question": "What is the estimated total cost for the year 2023?", "answer": "23800", "image": "v1_46.png", "token_len": 5, "sample_ppl": 2004.4501953125}
{"question": "How many books are there?", "answer": "63", "image": "v1_87.jpg", "token_len": 2, "sample_ppl": 474640.28125}
{"question": "What is the name of this landmark?", "answer": "baochu pagoda", "image": "v1_78.jpg", "token_len": 4, "sample_ppl": 41480.25}
{"question": "Who is the person in the bottom right?", "answer": "Jamie Dornan", "image": "v1_66.jpg", "token_len": 4, "sample_ppl": 616.6138305664062}
{"question": "What is in the right most bottle?", "answer": "mousse", "image": "v1_18.jpg", "token_len": 2, "sample_ppl": 54434028.0}
{"question": "What is y in the last equation?", "answer": "5<OR>=5", "image": "v1_5.png", "token_len": 5, "sample_ppl": 277721.8125}
{"question": "What fruit is the the right of plums?", "answer": "orange", "image": "v1_23.png", "token_len": 1, "sample_ppl": 134522863616.0}
{"question": "What is the price difference between diesel and regular gasoline?", "answer": "0.11", "image": "v1_9.png", "token_len": 4, "sample_ppl": 9254.0126953125}
{"question": "Based on the table, how much is Wilkins earning?", "answer": "2500<OR>2,500", "image": "v1_58.png", "token_len": 12, "sample_ppl": 58.59937286376953}
{"question": "Are which one of these two jets are larger in size?", "answer": "same", "image": "v1_30.jpg", "token_len": 1, "sample_ppl": 17619017007104.0}
{"question": "Which spot is the red car parking on?", "answer": "31", "image": "v1_21.jpg", "token_len": 2, "sample_ppl": 125767.15625}
{"question": "What is the number displayed on the motorcycle on the right?", "answer": "4", "image": "v1_28.jpg", "token_len": 1, "sample_ppl": 14178605056.0}
{"question": "Which chest xray disease can be found? (Options include: Atelectasis; Cardiomegaly; Effusion; Infiltration; Mass; Nodule; Pneumonia; Pneumothorax; Consolidation; Edema; Emphysema; Fibrosis; Pleural Thickening; Hernia.)", "answer": "Hernia", "image": "v1_83.png", "token_len": 3, "sample_ppl": 1366.2333984375}
{"question": "What should kids do after snap fingers?", "answer": "hop on one foot", "image": "v1_37.jpg", "token_len": 4, "sample_ppl": 665.1793823242188}
{"question": "What are all the scene text in the image?", "answer": "Connecticut law of 1642<AND>If any man or woman be a witch -- that is, hath or consulteth with a familiar spirit -- they shall be put to death", "image": "v1_93.jpg", "token_len": 38, "sample_ppl": 6.021345615386963}
{"question": "What type of currency does this banknote represent?", "answer": "Swede<OR>Kronor", "image": "v1_81.jpg", "token_len": 7, "sample_ppl": 20416.681640625}
{"question": "What is the highest fueling cost?", "answer": "130.96", "image": "v1_42.png", "token_len": 6, "sample_ppl": 65.05591583251953}
{"question": "Which are producers in this food web?", "answer": "Phytoplankton<AND>Seaweed", "image": "v1_99.png", "token_len": 11, "sample_ppl": 68.44707489013672}
{"question": "How many tomatoes are there?", "answer": "5", "image": "v1_86.jpg", "token_len": 1, "sample_ppl": 2791932928.0}
{"question": "What is the number displayed on the motorcycle ridden by the motorcyclist wearing a yellow suit?", "answer": "16", "image": "v1_28.jpg", "token_len": 2, "sample_ppl": 318658.40625}
{"question": "What should I do before cutting herbs, sausage, and mushrooms?", "answer": "tilt pan slightly", "image": "v1_34.jpg", "token_len": 4, "sample_ppl": 680.9981079101562}
{"question": "What are all the scene text in the image?", "answer": "S3302CD", "image": "v1_88.jpg", "token_len": 6, "sample_ppl": 47.267120361328125}
{"question": "Which category did the worst job in plastic recycling, considering the amount of plastic made and thrown out?", "answer": "packaging", "image": "v1_44.png", "token_len": 2, "sample_ppl": 3727301.5}
{"question": "I am getting two margherita pizza and one calzone. How much should I pay in total?", "answer": "25.8<OR>25,8", "image": "v1_13.jpg", "token_len": 11, "sample_ppl": 278.9140625}
{"question": "Which chest xray disease can be found? (Options include: Atelectasis; Cardiomegaly; Effusion; Infiltration; Mass; Nodule; Pneumonia; Pneumothorax; Consolidation; Edema; Emphysema; Fibrosis; Pleural Thickening; Hernia.)", "answer": "Infiltration", "image": "v1_84.png", "token_len": 3, "sample_ppl": 900.5117797851562}
{"question": "What is the name of this dish?", "answer": "mapo tofu", "image": "v1_70.png", "token_len": 3, "sample_ppl": 573872.375}
{"question": "What is the answer to the second equation on the right?", "answer": "7<OR>=7", "image": "v1_3.png", "token_len": 5, "sample_ppl": 966319.6875}
{"question": "What is the spatial relation between the frisbee and the man?", "answer": "above the man<OR>top left", "image": "v1_20.jpg", "token_len": 8, "sample_ppl": 8091.99462890625}
{"question": "What is the original price for pork belly before discount?", "answer": "14", "image": "v1_15.png", "token_len": 2, "sample_ppl": 290141.78125}
{"question": "Which car is on the parking spot 33?", "answer": "no<OR>empty", "image": "v1_21.jpg", "token_len": 5, "sample_ppl": 92445.5234375}
{"question": "Is the person bigger than the car?", "answer": "no", "image": "v1_31.png", "token_len": 1, "sample_ppl": 1446257098752.0}
{"question": "What is the name of this landmark?", "answer": "Trevi Fountain", "image": "v1_76.png", "token_len": 4, "sample_ppl": 1096.6561279296875}
{"question": "In which years did rowing and athletics have the same number of gold medals?", "answer": "2000<AND>2012", "image": "v1_57.jpg", "token_len": 11, "sample_ppl": 99.67390441894531}
{"question": "Which one is unsweetened?", "answer": "oat", "image": "v1_67.png", "token_len": 2, "sample_ppl": 8886111.0}
{"question": "What is the make of the car on the left?", "answer": "volkswagen", "image": "v1_73.jpg", "token_len": 3, "sample_ppl": 42170.65625}
{"question": "Which room is bigger, the double garage or the living room?", "answer": "double garage", "image": "v1_50.jpg", "token_len": 2, "sample_ppl": 11422360.0}
{"question": "What is the calories for the entire bag?", "answer": "275", "image": "v1_69.jpg", "token_len": 3, "sample_ppl": 23447.05078125}
{"question": "Based on the image, what is the total international awareness of Tina Fey?", "answer": "35%", "image": "v1_25.png", "token_len": 3, "sample_ppl": 2487.442138671875}
{"question": "Which continent is highlighted?", "answer": "Asia", "image": "v1_98.jpg", "token_len": 1, "sample_ppl": 993996963840.0}
{"question": "What is the estimated average standing charge for the year 2023?", "answer": "271", "image": "v1_46.png", "token_len": 3, "sample_ppl": 66794.4296875}
{"question": "What are all the French scene text in the image?", "answer": "HISTOIRE DE FRANCE<AND>De La préhistoire à ans jours<AND>Queelle Histoire", "image": "v1_96.jpg", "token_len": 25, "sample_ppl": 53.19852828979492}
{"question": "What is x in the equation?", "answer": "-1<AND>-5", "image": "v1_0.png", "token_len": 6, "sample_ppl": 30740.400390625}
{"question": "What is the name of this dish?", "answer": "pad thai", "image": "v1_72.png", "token_len": 2, "sample_ppl": 46231408.0}
{"question": "What is the index of the step when we need to add all purpose flour?", "answer": "third<OR> 3", "image": "v1_35.png", "token_len": 6, "sample_ppl": 8379.8037109375}
{"question": "Which department is the person who has the highest salary from?", "answer": "Administration", "image": "v1_58.png", "token_len": 1, "sample_ppl": 15548728475648.0}
{"question": "What are all the scene text in the image?", "answer": "MR. WILLIAM SHAKESPEARES<AND>COMEDIES, HISTORIES, & TRAGEDIES.<AND>publifhed according to the True Originall Copies.", "image": "v1_92.jpg", "token_len": 40, "sample_ppl": 10.851789474487305}
{"question": "What is the answer to the bottom left equation?", "answer": "12<OR>=12", "image": "v1_3.png", "token_len": 7, "sample_ppl": 7519.2626953125}
{"question": "What is the license plate number?", "answer": "AED-632", "image": "v1_95.jpg", "token_len": 6, "sample_ppl": 108.0401840209961}
{"question": "What is Japan's gdp in 2012?", "answer": "6,233.15 billion U.S. dollars", "image": "v1_56.png", "token_len": 13, "sample_ppl": 8.738053321838379}
{"question": "What are all the scene text in the image?", "answer": "have yourself a merry little Christmas", "image": "v1_90.jpg", "token_len": 6, "sample_ppl": 262.51824951171875}
{"question": "Based on the image, in which country does Tina Fey have the highest level of total awareness?", "answer": "Australia", "image": "v1_25.png", "token_len": 1, "sample_ppl": 49488195584.0}
{"question": "What is the second step suggested?", "answer": "identify your audience", "image": "v1_40.png", "token_len": 3, "sample_ppl": 10822.9990234375}
{"question": "Which year has the highest growth rate of median house price?", "answer": "2008", "image": "v1_55.png", "token_len": 4, "sample_ppl": 423.30615234375}
{"question": "What are all the scene text in the image?", "answer": "Luxmi Jewellers", "image": "v1_89.jpg", "token_len": 4, "sample_ppl": 268.9703369140625}
{"question": "what is the green logo on the car?", "answer": "monster", "image": "v1_75.jpg", "token_len": 1, "sample_ppl": 1.6501781671452869e+19}
{"question": "What is the name of this dish?", "answer": "Caprese Salad", "image": "v1_71.jpg", "token_len": 3, "sample_ppl": 21350.67578125}
{"question": "Which country has a below-average profit margin?", "answer": "India", "image": "v1_60.png", "token_len": 1, "sample_ppl": 152434376704.0}
{"question": "What is the average total fueling cost excluding the Ford F150?", "answer": "76.55<OR>76.56", "image": "v1_42.png", "token_len": 13, "sample_ppl": 189.8446807861328}
{"question": "How many gallons of supreme gasoline can I get with $50?", "answer": "13.6<OR>13.7", "image": "v1_9.png", "token_len": 11, "sample_ppl": 243.7108917236328}
{"question": "Which chest xray disease can be found? (Options include: Atelectasis; Cardiomegaly; Effusion; Infiltration; Mass; Nodule; Pneumonia; Pneumothorax; Consolidation; Edema; Emphysema; Fibrosis; Pleural Thickening; Hernia.)", "answer": "Cardiomegaly", "image": "v1_82.png", "token_len": 5, "sample_ppl": 63.564598083496094}
{"question": "What is the step after using probe to spread tire puncture?", "answer": "remove the repair", "image": "v1_39.jpg", "token_len": 3, "sample_ppl": 7184.74267578125}
{"question": "What is located to the right of the shampoo?", "answer": "conditioner", "image": "v1_18.jpg", "token_len": 2, "sample_ppl": 643898.0}
{"question": "What is the name of this landmark?", "answer": "Anbariya Mosque", "image": "v1_77.jpg", "token_len": 4, "sample_ppl": 7052.123046875}
{"question": "Is this apple organic?", "answer": "yes", "image": "v1_68.png", "token_len": 1, "sample_ppl": 12109362495488.0}
{"question": "What should I do after kneading the dough, before dividing it into pieces?", "answer": "warm place<AND>1 hour", "image": "v1_32.png", "token_len": 7, "sample_ppl": 2763.095947265625}
{"question": "What is the face value of this banknote?", "answer": "five<OR> 5", "image": "v1_79.jpg", "token_len": 6, "sample_ppl": 137937.1875}
{"question": "What is the cost of three bottles of Moet champagne?", "answer": "344.97", "image": "v1_11.jpg", "token_len": 6, "sample_ppl": 184.17784118652344}
{"question": "How many birds are there?", "answer": "6", "image": "v1_85.jpg", "token_len": 1, "sample_ppl": 18205689856.0}
{"question": "What should we add in the third step?", "answer": "milk", "image": "v1_36.jpg", "token_len": 2, "sample_ppl": 6301196.0}
{"question": "What is the color of the hat worn by the person in the front left?", "answer": "blue", "image": "v1_17.jpg", "token_len": 1, "sample_ppl": 532048248832.0}
{"question": "Who is the person on the left?", "answer": "Keira Knightley", "image": "v1_64.png", "token_len": 4, "sample_ppl": 1778.4400634765625}
{"question": "What earth's interior structure does number 2 indicate?", "answer": "mantle", "image": "v1_27.png", "token_len": 2, "sample_ppl": 39835496.0}
{"question": "What does this factory make?", "answer": "camera", "image": "v1_74.jpg", "token_len": 1, "sample_ppl": 3357590415212544.0}
{"question": "What is the difference in metric tonnes between the amount of plastic produced and the amount discarded?", "answer": "105", "image": "v1_44.png", "token_len": 3, "sample_ppl": 106182.7578125}
{"question": "Which country has the highest profit margin?", "answer": "Australia", "image": "v1_60.png", "token_len": 1, "sample_ppl": 49488195584.0}
{"question": "What should be drawn in the fourth step?", "answer": "nose", "image": "v1_38.jpg", "token_len": 2, "sample_ppl": 23411784.0}
{"question": "Which room is bigger, the master bedroom or the patio?", "answer": "master bedroom", "image": "v1_50.jpg", "token_len": 2, "sample_ppl": 5405841.5}
{"question": "In which month is the highest income generated?", "answer": "Feb", "image": "v1_62.png", "token_len": 1, "sample_ppl": 993996963840.0}
{"question": "Who is the person in the image?", "answer": "Michelle Yeoh", "image": "v1_65.png", "token_len": 3, "sample_ppl": 55141.234375}
{"question": "Should I add sugar when mixing egg and milk?", "answer": "no", "image": "v1_33.png", "token_len": 1, "sample_ppl": 134522863616.0}
{"question": "What is the answer to the second last equation on the right?", "answer": "2<OR>=2", "image": "v1_5.png", "token_len": 5, "sample_ppl": 138344.140625}
{"question": "Which step in the flowchart is drawn with a diamond shape?", "answer": "water boiled?", "image": "v1_53.png", "token_len": 3, "sample_ppl": 17367.74609375}
{"question": "What are all the Chinese scene text in the image?", "answer": "马曳<AND>著<AND>每个人都有自己的困境<AND>但总会被光亮吸引<AND>身不由己地慢慢靠近", "image": "v1_97.jpg", "token_len": 31, "sample_ppl": 20.266698837280273}
{"question": "What are the appliances in the kitchen in this floorplan?", "answer": "oven<AND>dishwasher", "image": "v1_49.jpg", "token_len": 6, "sample_ppl": 42298.49609375}
```
