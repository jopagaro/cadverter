//! API keys, in Windows Credential Manager.

const PROVIDERS: [&str; 2] = ["openai", "anthropic"];

pub fn load(provider: &str) -> Result<Option<String>, String> {
    check(provider)?;
    store::load(provider)
}

pub fn save(provider: &str, key: &str) -> Result<(), String> {
    check(provider)?;
    store::save(provider, key)
}

fn check(provider: &str) -> Result<(), String> {
    PROVIDERS.contains(&provider).then_some(()).ok_or_else(|| format!("unknown provider {provider}"))
}

#[cfg(windows)]
mod store {
    use keyring::{Entry, Error};

    fn entry(provider: &str) -> Result<Entry, String> {
        // Listed in Credential Manager as "openai API key.CADVERT".
        Entry::new("CADVERT", &format!("{provider} API key")).map_err(|e| e.to_string())
    }

    pub fn load(provider: &str) -> Result<Option<String>, String> {
        match entry(provider)?.get_password() {
            Ok(key) => Ok(Some(key)),
            Err(Error::NoEntry) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn save(provider: &str, key: &str) -> Result<(), String> {
        let entry = entry(provider)?;
        let saved = if key.is_empty() { entry.delete_credential() } else { entry.set_password(key) };
        match saved {
            Ok(()) | Err(Error::NoEntry) => Ok(()),
            Err(e) => Err(e.to_string()),
        }
    }
}

/// The shell runs on other systems for development only, and keeps keys until it quits.
#[cfg(not(windows))]
mod store {
    use std::{collections::BTreeMap, sync::Mutex};

    static KEYS: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

    pub fn load(provider: &str) -> Result<Option<String>, String> {
        Ok(KEYS.lock().unwrap().get(provider).cloned())
    }

    pub fn save(provider: &str, key: &str) -> Result<(), String> {
        let mut keys = KEYS.lock().unwrap();
        if key.is_empty() {
            keys.remove(provider)
        } else {
            keys.insert(provider.into(), key.into())
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn keeps_and_forgets_keys() {
        // The real store, so the key saved by someone who builds this is put back.
        let before = super::load("anthropic").unwrap().unwrap_or_default();
        super::save("anthropic", "sk-ant-test").unwrap();
        assert_eq!(super::load("anthropic").unwrap().as_deref(), Some("sk-ant-test"));
        super::save("anthropic", "").unwrap();
        assert_eq!(super::load("anthropic").unwrap(), None);
        super::save("anthropic", "").unwrap();
        super::save("anthropic", &before).unwrap();
        assert!(super::load("elsewhere").is_err());
    }
}
