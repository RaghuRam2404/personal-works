from bpe.pairs import merge_pair, get_pair_counts
from gpt.data import split_text, encode_splits
import hashlib, json
import pickle

class BasicBPETokenizer:
    
    def __init__(self):
        self.merges : dict[tuple[int, int], int] = {} #stored in insertion order
        self.vocab : dict[int, bytes] = {i:bytes([i]) for i in range(256)}
    
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
        
    def train(self, text: str, vocab_size: int, verbose: bool = False, save_model: bool = False, file_name = "./artifacts/bpe.json") -> list[dict]:
        assert vocab_size > self.vocab_size, f"vocab size need to be greater than {self.vocab_size}"
        
        num_merges = vocab_size - self.vocab_size
        ids = list(map(int, text.encode("utf-8")))
        in_tokens = len(ids)

        for i in range(num_merges):
            counts = get_pair_counts(ids)
            if len(counts) == 0:
                break
            max_occurence_pair = max(counts, key=counts.get)
            new_token = self.vocab_size
            self.vocab[new_token] = self.vocab[max_occurence_pair[0]] + self.vocab[max_occurence_pair[1]]
            self.merges[max_occurence_pair] = new_token
            if verbose:
                print(f"Merging {max_occurence_pair} into new token {new_token}")
            ids = merge_pair(ids, max_occurence_pair, new_token)
            
        if verbose:
            print(f"Input tokens: {in_tokens}, after bpe - tokens: {len(ids)}")
            print(f"Compression: {in_tokens/len(ids):.2f}x")
            
        if save_model:
            self.save(text, file_name)
            
        return self.merges
    
    def encode(self, text: str) -> list[int]:
        tokens = list(map(int,text.encode('utf-8')))
        while len(tokens) >= 2:
            pair = get_pair_counts(tokens)
            min_pair = min(pair.keys(), key=lambda p: self.merges.get(p, float("inf")))
            if min_pair not in self.merges:
                break
            new_token = self.merges[min_pair]
            tokens = merge_pair(tokens, min_pair, new_token)
        return tokens

    
    def decode(self, tokens: list[int]) -> str:
        out = b"".join(self.vocab[t] for t in tokens)
        out = out.decode('utf-8', errors="replace")
        return out
    
    def fingerprint(self):
        merges_str = str(list(self.merges.items()))
        return hashlib.sha256(merges_str.encode("utf-8")).hexdigest() 
    
    def save(self, train_text, filename) -> None:
        hash = hashlib.sha256(train_text.encode("utf-8")).hexdigest()
        file_content = {}
        file_content['format'] = "basic-byte-bpe"
        merges_list = []
        for (a,b), ntoken in self.merges.items():
            merges_list.append([a,b,ntoken])
        file_content['merges'] = merges_list
        file_content['training_text_hash'] = hash
        file_content['pretokenization'] = None
        file_content['special_tokens'] = {}
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(file_content, file, indent=4)
    
    def load(self, file_name):
        with open(file_name, "r", encoding="utf-8") as file:
            loaded_data = json.load(file)
        self.merges = loaded_data['merges']
        self.merges = {(a,b):new_token for a,b,new_token in loaded_data['merges']}
        self.vocab = {i:bytes([i]) for i in range(256)}
        for idx, (key, value) in enumerate(self.merges.items()):
            self.vocab[idx+256] = self.vocab[key[0]] + self.vocab[key[1]]

a = {"merges":[[1,2,10], [3,4,9]]}
with open("./test.json", "w", encoding="utf-8") as file:
    json.dump(a, file)



if __name__ == "main":
    
    file_name = "./bpe/train_tokenizer.txt"
    file_name = "./data/shakespeare.txt"
    with open(file_name) as f:
        text = f.read()#.replace("\n", " ")
    tokenizer = BasicBPETokenizer()
    tokenizer.train(text, vocab_size=512, verbose=True, save_model=True)
    tokenizer.vocab
    tokenizer.save(text, "./artifacts/bpe.json")
    
    newt = BasicBPETokenizer()
    newt.load("./artifacts/bpe.json")
    newt.merges
    newt.vocab
    newt.decode([337])
    
    def measure(label, s):
        n_bytes = len(s.encode("utf-8"))
        n_tokens = len(newt.encode(s))
        print(f"{label:35} bytes={n_bytes:>8} tokens={n_tokens:>8} bytes/token={n_bytes/n_tokens:.2f}")
        return n_bytes, n_tokens

    train_text, val_text = split_text(text)
    measure("val excerpt (first 10,000 chars)", val_text[:10000])
    measure("வணக்கம்", "வணக்கம்")                 # 21 bytes
    measure("English sentence", "To be, or not to be, that is the question.")

    # full-split token counts (needed for Session 4)
    _, n_train = measure("train_text", train_text)
    _, n_val   = measure("val_text", val_text)

    # 1024-token context in characters vs 1024 bytes
    chars_per_token = len(train_text) / n_train
    print(f"1024 tokens ≈ {1024 * chars_per_token:.0f} characters; 1024 bytes ≈ 1024 characters")

    """
    val excerpt (first 10,000 chars)    bytes=   10000 tokens=    5053 bytes/token=1.98
    வணக்கம்                             bytes=      21 tokens=      21 bytes/token=1.00
    English sentence                    bytes=      42 tokens=      17 bytes/token=2.47
    train_text                          bytes= 1003854 tokens=  511316 bytes/token=1.96
    val_text                            bytes=  111540 tokens=   56894 bytes/token=1.96
    1024 tokens ≈ 2010 characters; 1024 bytes ≈ 1024 characters
    """
    
    with open("./data/shakespeare.txt") as f:
        text = f.read()
    bpe = BasicBPETokenizer()
    bpe.load("./artifacts/bpe.json")
    tr_text, tt_text = split_text(text)
    tr_tokens, tt_tokens = encode_splits(bpe, tr_text, tt_text)
    assert bpe.decode(tr_tokens) == tr_text
    assert bpe.decode(tt_tokens) == tt_text
    
    with open("./artifacts/train_tokens.pkl", "wb") as f:
        pickle.dump(tr_tokens, f)
    with open("./artifacts/test_tokens.pkl", "wb") as f:
        pickle.dump(tt_tokens, f)
    
    with open("./artifacts/train_tokens.pkl", "rb") as f:
        tr_tokens = pickle.load(f)
    with open("./artifacts/test_tokens.pkl", "rb") as f:
        tt_tokens = pickle.load(f)

    
    
    for (a,b),ntoken in tokenizer.merges.items():
        print(a,b,ntoken)
    
    tokenizer.decode(tokenizer.encode("First Citizen:\nFirst, you know Caius Marcius is chief enemy to the people."))

    tokenizer.decode([104, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 32, 240, 159, 145, 139])
    test_str = "hello world 👋"
    len(test_str)
    test_str = "When confronting all this complexity, especially as an engineer"
    assert tokenizer.decode(tokenizer.encode(test_str)) == test_str
    test_str = "Ｕｎｉｃｏｄｅ! 🅤🅝🅘🅒🅞🅓🅔‽ 🇺‌🇳‌🇮‌🇨‌🇴‌🇩‌🇪! 😄"
    assert tokenizer.decode(tokenizer.encode(test_str)) == test_str
    
    len(list(map(int, test_str.encode('utf-8')))), len(tokenizer.encode(test_str))


    "abcd".encode('utf-8')
    ord("a")

    text = "안녕하세요 👋 Hello in korean"
    list(text.encode('utf-8'))

    list("안".encode('utf-8')) 
    # utf-8 [236, 149, 136]
    # utf-16 [255, 254, 72, 197]
    # utf-32 [255, 254, 0, 0, 72, 197, 0, 0]

    with open("./bpe/train_tokenizer.txt") as f:
        text = f.read()#.replace("\n", " ")
    tokens = text.encode("utf-8")
    tokens = list(map(int, tokens))
    print(f"Token length: {len(tokens)}")

    vocab = {i: bytes([i]) for i in range(256)}
    len(vocab)
    bytes([1])

    ids = list(tokens)
    vocab_size = 276 #final desired vocab size
    bytes_count = 256
    num_merges = vocab_size - bytes_count
    merges = {}

    for i in range(num_merges):
        counts = get_pair_counts(ids)
        max_occurence_pair = max(counts, key=counts.get)
        new_token = bytes_count + i
        merges[max_occurence_pair] = new_token
        print(f"Merging {max_occurence_pair} with new token {new_token}")
        ids = merge_pair(ids, max_occurence_pair, new_token)
        
    merges #trained object
    


