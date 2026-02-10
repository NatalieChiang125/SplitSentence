
import sys

from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
from wordfreq import word_frequency

# 靜音警告
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

from nltk.corpus import words
nltk.download('words', quiet=True)


# 模型載入
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")


word_set = set(w.upper() for w in words.words())

# 分割字串
def string_split(s,word_set):
    results = []

    def backtrack(start, path):
        # 處理到字串末端，加入結果
        if start == len(s):
            results.append(path[:])
            return
        # 嘗試所有切割點
        for end in range(start + 1, len(s) + 1):
            candidate = s[start:end]

            # 只接受字典裡的字，且長度1的單字只接受A和I
            if candidate in word_set and (len(candidate) > 1 or candidate == "A" or candidate == "I"):
                path.append(candidate)
                backtrack(end, path)
                path.pop() # 回溯，移除最後一個詞來嘗試下一個切割方式
    backtrack(0, [])
    return results

# 語法合理性 (主詞動詞)
def is_grammatically_valid(sentence):
    import nltk
    text = " ".join(sentence)
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)

    if not tagged:
        return False

    # 轉成方便查詢的 tag list
    tags = [tag for _, tag in tagged]
    words = [word.upper() for word, _ in tagged]

    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        # 陳述句主動詞搭配
        if ((w1 == "YOU" and w2 in ["AM", "IS"]) or
           (w1 == "HE" and w2 in ["ARE", "AM"]) or
           (w1 == "I" and w2 in ["IS", "ARE"]) or
           (w1 == "THEY" and w2 in ["IS", "AM"]) or
           (w1 == "WE" and w2 in ["IS", "AM"]) or
           (w1 == "SHE" and w2 in ["ARE", "AM"])):
            return False
        # 疑問句主動詞搭配
        if (w2 == "YOU" and w1 in ["IS", "AM"]) or \
           (w2 == "HE" and w1 in ["ARE", "AM"]) or \
           (w2 == "SHE" and w1 in ["ARE", "AM"]) or \
           (w2 == "I" and w1 in ["IS", "ARE"]) or \
           (w2 in ["WE", "THEY"] and w1 in ["IS", "AM"]):
            return False

    # 祈使句: 動詞開頭 + 受詞或介係詞
    # e.g. "MEET ME AT THE PARK", "TAKE A SEAT"
    if tags[0] in ["VB", "VBP", "NN"]:  # 有時會被誤標成 NN
        if any(t in ["PRP", "NN", "NNS", "IN", "DT"] for t in tags[1:]):
            return True

    # 疑問句類型一: 疑問詞開頭
    # e.g. "WHO ARE YOU", "WHAT IS THIS"
    if tags[0] in ["WP", "WRB", "WDT"]:
        if any(t.startswith("VB") for t in tags[1:]) and any(t in ["PRP", "NN"] for t in tags[1:]):
            return True

    # 疑問句類型二: 助動詞開頭
    # e.g. "CAN YOU HELP ME", "DO THEY RUN"
    if words[0] in ["CAN", "DO", "DOES", "DID", "WILL", "WOULD", "SHOULD", "COULD", "MAY", "MIGHT", "MUST"]:
        if len(tags) >= 3 and tags[1] in ["PRP", "NN"] and tags[2].startswith("VB"):
            return True

    # 感嘆句: 疑問副詞開頭 + 形容詞或名詞
    # e.g. "HOW BEAUTIFUL", "WHAT A DAY"
    if tags[0] in ["WRB", "WDT"]:
        if any(t in ["JJ", "NN", "NNS"] for t in tags[1:]):
            return True

    # 陳述句    
    has_subject = any(t in ["PRP", "NN", "NNS", "NNP"] for t in tags)
    has_verb = any(t.startswith("VB") for t in tags)
    if has_subject and has_verb:
        return True

    # 其餘情況視為合理句（保守策略）
    return True


# 模型評分
def score_sentence(sentence):
    text = " ".join(w.lower() for w in sentence)
    inputs = tokenizer(text, return_tensors="pt") # 將文字轉成 token tensors
    with torch.no_grad():
        loss = model(**inputs, labels=inputs["input_ids"]).loss
    return -loss.item()

# 混和分數 (模型分數+詞頻加分)
def mix_score(sentence):
    score=score_sentence(sentence)
    freq_score=0
    for w in sentence:
        f=word_frequency(w.lower(), "en")
        freq_score+=f;
    return score+(freq_score*300)

# 挑選最合理的句子
def is_reason(candidates, threshold=-6):
    best_score = float("-inf")
    best_sentence = None
    for cand in candidates:
        score = mix_score(cand)
        
        if score > best_score:
            best_score = score
            best_sentence = cand
            
    # 若最佳分數達到門檻就回傳，否則認為 Nonsense
    if best_sentence and best_score >= threshold  and is_grammatically_valid(cand):
        return best_sentence
    else:
        return None


def main():
    s=sys.stdin.readline().strip().upper()
    
    result=string_split(s,word_set) # 產生所有可能的切割句子
        
    best=is_reason(result, threshold=-6)
    if best:
        print(" ".join(best))
    else:
        print("Nonsense")

if __name__ == "__main__":
    main()
    
